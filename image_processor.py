"""
Image Processor Module
Handles image preprocessing and post-processing for SegFormer models.
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from typing import Tuple, Optional, List
import streamlit as st


class ImageProcessor:
    """Image preprocessing and post-processing utilities"""
    
    def __init__(self):
        """Initialize the image processor"""
        self.supported_formats = ['png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp']
    
    def preprocess_image(
        self, 
        image: Image.Image, 
        target_size: Optional[Tuple[int, int]] = None,
        normalize: bool = True
    ) -> Image.Image:
        """
        Preprocess image for SegFormer model
        
        Args:
            image: Input PIL Image
            target_size: Target size for resizing (width, height)
            normalize: Whether to normalize the image
            
        Returns:
            Preprocessed PIL Image
        """
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize if target size is specified
        if target_size is not None:
            image = image.resize(target_size, Image.Resampling.LANCZOS)
        
        return image
    
    def enhance_image(
        self, 
        image: Image.Image, 
        brightness: float = 1.0,
        contrast: float = 1.0,
        saturation: float = 1.0,
        sharpness: float = 1.0
    ) -> Image.Image:
        """
        Enhance image with various adjustments
        
        Args:
            image: Input PIL Image
            brightness: Brightness factor (0.0 to 2.0)
            contrast: Contrast factor (0.0 to 2.0)
            saturation: Saturation factor (0.0 to 2.0)
            sharpness: Sharpness factor (0.0 to 2.0)
            
        Returns:
            Enhanced PIL Image
        """
        # Apply brightness adjustment
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(brightness)
        
        # Apply contrast adjustment
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(contrast)
        
        # Apply saturation adjustment
        if saturation != 1.0:
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(saturation)
        
        # Apply sharpness adjustment
        if sharpness != 1.0:
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(sharpness)
        
        return image
    
    def apply_filters(
        self, 
        image: Image.Image, 
        blur_radius: float = 0.0,
        edge_enhance: bool = False,
        emboss: bool = False
    ) -> Image.Image:
        """
        Apply various filters to the image
        
        Args:
            image: Input PIL Image
            blur_radius: Blur radius (0.0 for no blur)
            edge_enhance: Whether to enhance edges
            emboss: Whether to apply emboss effect
            
        Returns:
            Filtered PIL Image
        """
        # Apply blur
        if blur_radius > 0.0:
            image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        # Apply edge enhancement
        if edge_enhance:
            image = image.filter(ImageFilter.EDGE_ENHANCE)
        
        # Apply emboss
        if emboss:
            image = image.filter(ImageFilter.EMBOSS)
        
        return image
    
    def create_overlay(
        self, 
        original_image: Image.Image, 
        segmentation_map: Image.Image, 
        alpha: float = 0.6
    ) -> Image.Image:
        """
        Create an overlay of segmentation map on original image
        
        Args:
            original_image: Original PIL Image
            segmentation_map: Segmentation map PIL Image
            alpha: Transparency factor (0.0 to 1.0)
            
        Returns:
            Overlay PIL Image
        """
        # Ensure both images have the same size
        if original_image.size != segmentation_map.size:
            segmentation_map = segmentation_map.resize(original_image.size, Image.Resampling.LANCZOS)
        
        # Convert to numpy arrays
        original_array = np.array(original_image)
        seg_array = np.array(segmentation_map)
        
        # Create overlay
        overlay = cv2.addWeighted(original_array, 1 - alpha, seg_array, alpha, 0)
        
        return Image.fromarray(overlay)
    
    def extract_region(
        self, 
        image: Image.Image, 
        segmentation_map: np.ndarray,
        class_id: int
    ) -> Optional[Image.Image]:
        """
        Extract a specific region from the image based on segmentation
        
        Args:
            image: Original PIL Image
            segmentation_map: Segmentation map as numpy array
            class_id: Class ID to extract
            
        Returns:
            Extracted region as PIL Image or None if not found
        """
        # Create mask for the specified class
        mask = segmentation_map == class_id
        
        if not np.any(mask):
            return None
        
        # Convert image to numpy array
        image_array = np.array(image)
        
        # Apply mask
        masked_image = image_array.copy()
        masked_image[~mask] = 0
        
        return Image.fromarray(masked_image)
    
    def get_image_statistics(self, image: Image.Image) -> dict:
        """
        Get statistical information about the image
        
        Args:
            image: Input PIL Image
            
        Returns:
            Dictionary containing image statistics
        """
        # Convert to numpy array
        image_array = np.array(image)
        
        # Calculate statistics
        stats = {
            'size': image.size,
            'mode': image.mode,
            'mean_rgb': tuple(np.mean(image_array, axis=(0, 1))),
            'std_rgb': tuple(np.std(image_array, axis=(0, 1))),
            'min_rgb': tuple(np.min(image_array, axis=(0, 1))),
            'max_rgb': tuple(np.max(image_array, axis=(0, 1))),
            'total_pixels': image_array.shape[0] * image_array.shape[1]
        }
        
        # Calculate histogram if RGB
        if image.mode == 'RGB':
            hist_r = np.histogram(image_array[:, :, 0], bins=256, range=(0, 256))[0]
            hist_g = np.histogram(image_array[:, :, 1], bins=256, range=(0, 256))[0]
            hist_b = np.histogram(image_array[:, :, 2], bins=256, range=(0, 256))[0]
            
            stats['histogram_r'] = hist_r
            stats['histogram_g'] = hist_g
            stats['histogram_b'] = hist_b
        
        return stats
    
    def validate_image(self, image: Image.Image) -> Tuple[bool, str]:
        """
        Validate if the image is suitable for processing
        
        Args:
            image: Input PIL Image
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check image size
        if image.size[0] < 32 or image.size[1] < 32:
            return False, "画像サイズが小さすぎます（最小32x32ピクセル）"
        
        if image.size[0] > 4096 or image.size[1] > 4096:
            return False, "画像サイズが大きすぎます（最大4096x4096ピクセル）"
        
        # Check image mode
        if image.mode not in ['RGB', 'L', 'RGBA']:
            return False, f"サポートされていない画像モード: {image.mode}"
        
        return True, "画像は有効です"
    
    def resize_image(
        self, 
        image: Image.Image, 
        target_size: Tuple[int, int],
        maintain_aspect_ratio: bool = True
    ) -> Image.Image:
        """
        Resize image to target size
        
        Args:
            image: Input PIL Image
            target_size: Target size (width, height)
            maintain_aspect_ratio: Whether to maintain aspect ratio
            
        Returns:
            Resized PIL Image
        """
        if maintain_aspect_ratio:
            # Calculate aspect ratio
            aspect_ratio = image.size[0] / image.size[1]
            target_aspect_ratio = target_size[0] / target_size[1]
            
            if aspect_ratio > target_aspect_ratio:
                # Image is wider than target
                new_width = target_size[0]
                new_height = int(target_size[0] / aspect_ratio)
            else:
                # Image is taller than target
                new_height = target_size[1]
                new_width = int(target_size[1] * aspect_ratio)
            
            # Resize
            resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Create new image with target size and paste resized image
            new_image = Image.new(image.mode, target_size, (0, 0, 0))
            paste_x = (target_size[0] - new_width) // 2
            paste_y = (target_size[1] - new_height) // 2
            new_image.paste(resized_image, (paste_x, paste_y))
            
            return new_image
        else:
            return image.resize(target_size, Image.Resampling.LANCZOS) 