"""
SegFormer Model Manager
Handles SegFormer model loading, inference, and segmentation processing.
"""

import torch
import numpy as np
from PIL import Image
import time
from typing import Dict, Any, List, Tuple, Optional
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
import streamlit as st


class SegFormerModel:
    """SegFormer model manager for semantic segmentation"""
    
    def __init__(self):
        """Initialize the SegFormer model manager"""
        self.model = None
        self.processor = None
        self.model_name = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.attention_maps = []
        self.feature_maps = []
        
    def load_model(self, model_name: str) -> bool:
        """
        Load SegFormer model and processor
        
        Args:
            model_name: Name of the SegFormer model to load
            
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            if self.model_name == model_name and self.model is not None:
                return True
            
            with st.spinner(f"Loading SegFormer model: {model_name}"):
                # Load processor
                self.processor = SegformerImageProcessor.from_pretrained(model_name)
                
                # Load model
                self.model = SegformerForSemanticSegmentation.from_pretrained(model_name)
                self.model.to(self.device)
                self.model.eval()
                
                self.model_name = model_name
                
                # Register hooks for attention and feature maps
                self._register_hooks()
            
            return True
            
        except Exception as e:
            st.error(f"Error loading model {model_name}: {str(e)}")
            return False
    
    def _register_hooks(self):
        """Register hooks to capture attention and feature maps"""
        self.attention_maps = []
        self.feature_maps = []
        
        def attention_hook(module, input, output):
            """Hook to capture attention maps"""
            if hasattr(output, 'attentions') and output.attentions is not None:
                self.attention_maps.extend(output.attentions)
        
        def feature_hook(module, input, output):
            """Hook to capture feature maps"""
            if isinstance(output, torch.Tensor):
                self.feature_maps.append(output.detach().cpu().numpy())
        
        # Register hooks on attention layers
        for name, module in self.model.named_modules():
            if 'attention' in name.lower():
                module.register_forward_hook(attention_hook)
            if 'encoder.layer' in name:
                module.register_forward_hook(feature_hook)
    
    def segment_image(
        self, 
        image: Image.Image, 
        confidence_threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Perform semantic segmentation on an image
        
        Args:
            image: Input PIL Image
            confidence_threshold: Confidence threshold for predictions
            
        Returns:
            Dictionary containing segmentation results
        """
        if self.model is None or self.processor is None:
            raise ValueError("Model not loaded. Please load a model first.")
        
        start_time = time.time()
        
        # Clear previous attention and feature maps
        self.attention_maps = []
        self.feature_maps = []
        
        # Prepare image
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Perform inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
        
        # Post-process results
        upsampled_logits = torch.nn.functional.interpolate(
            logits, 
            size=image.size[::-1],  # PIL size is (width, height)
            mode="bilinear", 
            align_corners=False
        )
        
        # Get predictions
        pred_seg = upsampled_logits.argmax(dim=1)[0]
        pred_seg = pred_seg.cpu().numpy()
        
        # Get confidence scores
        probabilities = torch.nn.functional.softmax(upsampled_logits, dim=1)
        confidence_scores = probabilities.max(dim=1)[0][0].cpu().numpy()
        
        # Apply confidence threshold
        mask = confidence_scores >= confidence_threshold
        pred_seg_filtered = pred_seg.copy()
        pred_seg_filtered[~mask] = 0  # Set low confidence pixels to background
        
        # Create segmentation map
        segmentation_map = self._create_segmentation_map(pred_seg_filtered)
        
        # Calculate statistics
        detected_classes = self._get_detected_classes(pred_seg_filtered, confidence_scores)
        class_distribution = self._get_class_distribution(pred_seg_filtered)
        
        processing_time = time.time() - start_time
        
        return {
            'segmentation_map': segmentation_map,
            'pred_seg': pred_seg,
            'confidence_scores': confidence_scores,
            'detected_classes': detected_classes,
            'class_distribution': class_distribution,
            'average_confidence': float(confidence_scores.mean()),
            'max_confidence': float(confidence_scores.max()),
            'min_confidence': float(confidence_scores.min()),
            'processing_time': processing_time,
            'model_name': self.model_name,
            'image_size': image.size,
            'input_size': inputs['pixel_values'].shape[-2:],
            'output_size': pred_seg.shape,
            'attention_maps': self.attention_maps,
            'feature_maps': self.feature_maps
        }
    
    def _create_segmentation_map(self, pred_seg: np.ndarray) -> Image.Image:
        """
        Create a colored segmentation map from predictions
        
        Args:
            pred_seg: Prediction array
            
        Returns:
            Colored segmentation map as PIL Image
        """
        # Get color palette from model config
        if hasattr(self.model.config, 'id2label'):
            num_classes = len(self.model.config.id2label)
        else:
            num_classes = pred_seg.max() + 1
        
        # Create color palette
        colors = self._generate_color_palette(num_classes)
        
        # Create colored segmentation map
        colored_seg = np.zeros((*pred_seg.shape, 3), dtype=np.uint8)
        
        for class_id in range(num_classes):
            mask = pred_seg == class_id
            colored_seg[mask] = colors[class_id]
        
        return Image.fromarray(colored_seg)
    
    def _generate_color_palette(self, num_classes: int) -> List[Tuple[int, int, int]]:
        """
        Generate a color palette for segmentation classes
        
        Args:
            num_classes: Number of classes
            
        Returns:
            List of RGB color tuples
        """
        # Use a predefined color palette for common datasets
        if num_classes <= 150:  # ADE20K
            # Generate colors using HSV space for better distinction
            colors = []
            for i in range(num_classes):
                hue = (i * 137.508) % 360  # Golden angle approximation
                saturation = 0.7 + 0.3 * (i % 3)  # Vary saturation
                value = 0.8 + 0.2 * (i % 2)  # Vary brightness
                
                # Convert HSV to RGB
                h = hue / 60
                c = value * saturation
                x = c * (1 - abs(h % 2 - 1))
                m = value - c
                
                if h < 1:
                    r, g, b = c, x, 0
                elif h < 2:
                    r, g, b = x, c, 0
                elif h < 3:
                    r, g, b = 0, c, x
                elif h < 4:
                    r, g, b = 0, x, c
                elif h < 5:
                    r, g, b = x, 0, c
                else:
                    r, g, b = c, 0, x
                
                colors.append((
                    int((r + m) * 255),
                    int((g + m) * 255),
                    int((b + m) * 255)
                ))
            
            return colors
        else:
            # Fallback to random colors
            np.random.seed(42)
            return [tuple(np.random.randint(0, 255, 3)) for _ in range(num_classes)]
    
    def _get_detected_classes(
        self, 
        pred_seg: np.ndarray, 
        confidence_scores: np.ndarray
    ) -> List[Tuple[str, float]]:
        """
        Get list of detected classes with their average confidence
        
        Args:
            pred_seg: Prediction array
            confidence_scores: Confidence scores array
            
        Returns:
            List of (class_name, average_confidence) tuples
        """
        detected_classes = []
        unique_classes = np.unique(pred_seg)
        
        for class_id in unique_classes:
            if class_id == 0:  # Skip background
                continue
                
            mask = pred_seg == class_id
            avg_confidence = float(confidence_scores[mask].mean())
            
            # Get class name
            if hasattr(self.model.config, 'id2label') and class_id in self.model.config.id2label:
                class_name = self.model.config.id2label[class_id]
            else:
                class_name = f"Class {class_id}"
            
            detected_classes.append((class_name, avg_confidence))
        
        # Sort by confidence
        detected_classes.sort(key=lambda x: x[1], reverse=True)
        return detected_classes
    
    def _get_class_distribution(self, pred_seg: np.ndarray) -> Dict[str, int]:
        """
        Get pixel count distribution for each class
        
        Args:
            pred_seg: Prediction array
            
        Returns:
            Dictionary mapping class names to pixel counts
        """
        distribution = {}
        unique_classes, counts = np.unique(pred_seg, return_counts=True)
        
        for class_id, count in zip(unique_classes, counts):
            if hasattr(self.model.config, 'id2label') and class_id in self.model.config.id2label:
                class_name = self.model.config.id2label[class_id]
            else:
                class_name = f"Class {class_id}"
            
            distribution[class_name] = int(count)
        
        return distribution
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model
        
        Returns:
            Dictionary containing model information
        """
        if self.model is None:
            return {}
        
        config = self.model.config
        
        return {
            'model_name': self.model_name,
            'architecture': 'SegFormer',
            'num_parameters': sum(p.numel() for p in self.model.parameters()),
            'num_trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            'input_size': getattr(config, 'image_size', 'Variable'),
            'num_classes': getattr(config, 'num_labels', 'Unknown'),
            'hidden_size': getattr(config, 'hidden_size', 'Unknown'),
            'num_attention_heads': getattr(config, 'num_attention_heads', 'Unknown'),
            'num_layers': getattr(config, 'num_encoder_blocks', 'Unknown'),
            'patch_size': getattr(config, 'patch_size', 'Unknown'),
            'stride_size': getattr(config, 'stride_size', 'Unknown'),
            'semantic_loss_ignore_index': getattr(config, 'semantic_loss_ignore_index', 'Unknown'),
            'device': str(self.device),
            'model_type': 'SegFormer'
        }
    
    def get_attention_maps(self) -> List[torch.Tensor]:
        """Get captured attention maps"""
        return self.attention_maps
    
    def get_feature_maps(self) -> List[np.ndarray]:
        """Get captured feature maps"""
        return self.feature_maps
    
    def clear_maps(self):
        """Clear stored attention and feature maps"""
        self.attention_maps = []
        self.feature_maps = [] 