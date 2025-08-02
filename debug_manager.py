"""
Debug Manager Module
Handles collection and management of debug information for SegFormer models.
"""

import torch
import numpy as np
import time
import psutil
from typing import Dict, Any, List, Optional
import streamlit as st


class DebugManager:
    """Debug manager for SegFormer models"""
    
    def __init__(self):
        """Initialize the debug manager"""
        self.debug_info = {}
        self.performance_metrics = {}
    
    def collect_debug_info(self, segformer_model, segmentation_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Collect comprehensive debug information
        
        Args:
            segformer_model: SegFormer model instance
            segmentation_result: Result from segmentation
            
        Returns:
            Dictionary containing debug information
        """
        debug_info = {}
        
        # Model information
        debug_info['model_info'] = segformer_model.get_model_info()
        
        # Performance metrics
        debug_info['performance_metrics'] = self._collect_performance_metrics(segformer_model)
        
        # Memory usage
        debug_info['memory_usage'] = self._collect_memory_usage()
        
        # Processing details
        debug_info['processing_details'] = self._collect_processing_details(segmentation_result)
        
        # Attention maps
        attention_maps = segformer_model.get_attention_maps()
        if attention_maps:
            debug_info['attention_maps'] = self._process_attention_maps(attention_maps)
        
        # Feature maps
        feature_maps = segformer_model.get_feature_maps()
        if feature_maps:
            debug_info['feature_maps'] = self._process_feature_maps(feature_maps)
        
        # Model architecture details
        debug_info['architecture_details'] = self._collect_architecture_details(segformer_model)
        
        # Input/output analysis
        debug_info['io_analysis'] = self._analyze_input_output(segmentation_result)
        
        return debug_info
    
    def _collect_performance_metrics(self, segformer_model) -> Dict[str, Any]:
        """Collect performance metrics"""
        metrics = {}
        
        # Model parameters
        if segformer_model.model is not None:
            total_params = sum(p.numel() for p in segformer_model.model.parameters())
            trainable_params = sum(p.numel() for p in segformer_model.model.parameters() if p.requires_grad)
            
            metrics['total_parameters'] = total_params
            metrics['trainable_parameters'] = trainable_params
            metrics['non_trainable_parameters'] = total_params - trainable_params
            metrics['parameter_efficiency'] = trainable_params / total_params if total_params > 0 else 0
        
        # Device information
        metrics['device'] = str(segformer_model.device)
        metrics['cuda_available'] = torch.cuda.is_available()
        
        if torch.cuda.is_available():
            metrics['gpu_name'] = torch.cuda.get_device_name(0)
            metrics['gpu_memory_total'] = torch.cuda.get_device_properties(0).total_memory
            metrics['gpu_memory_allocated'] = torch.cuda.memory_allocated(0)
            metrics['gpu_memory_cached'] = torch.cuda.memory_reserved(0)
        
        return metrics
    
    def _collect_memory_usage(self) -> Dict[str, Any]:
        """Collect memory usage information"""
        memory_info = {}
        
        # System memory
        system_memory = psutil.virtual_memory()
        memory_info['system_total'] = system_memory.total
        memory_info['system_available'] = system_memory.available
        memory_info['system_used'] = system_memory.used
        memory_info['system_percent'] = system_memory.percent
        
        # Process memory
        process = psutil.Process()
        process_memory = process.memory_info()
        memory_info['process_rss'] = process_memory.rss
        memory_info['process_vms'] = process_memory.vms
        
        return memory_info
    
    def _collect_processing_details(self, segmentation_result: Dict[str, Any]) -> Dict[str, Any]:
        """Collect processing details from segmentation result"""
        details = {}
        
        # Timing information
        details['processing_time'] = segmentation_result.get('processing_time', 0)
        details['model_name'] = segmentation_result.get('model_name', 'Unknown')
        
        # Image information
        details['input_size'] = segmentation_result.get('input_size', (0, 0))
        details['output_size'] = segmentation_result.get('output_size', (0, 0))
        details['image_size'] = segmentation_result.get('image_size', (0, 0))
        
        # Segmentation statistics
        details['num_detected_classes'] = len(segmentation_result.get('detected_classes', []))
        details['average_confidence'] = segmentation_result.get('average_confidence', 0)
        details['max_confidence'] = segmentation_result.get('max_confidence', 0)
        details['min_confidence'] = segmentation_result.get('min_confidence', 0)
        
        return details
    
    def _process_attention_maps(self, attention_maps: List[torch.Tensor]) -> Dict[str, Any]:
        """Process attention maps for visualization"""
        attention_info = {}
        
        if not attention_maps:
            return attention_info
        
        # Convert to numpy arrays
        attention_arrays = []
        for attn in attention_maps:
            if hasattr(attn, 'cpu'):
                attn = attn.cpu().numpy()
            if isinstance(attn, np.ndarray):
                attention_arrays.append(attn)
        
        attention_info['num_maps'] = len(attention_arrays)
        attention_info['shapes'] = [attn.shape for attn in attention_arrays]
        
        # Calculate statistics
        if attention_arrays:
            attention_info['mean_attention'] = [float(np.mean(attn)) for attn in attention_arrays]
            attention_info['max_attention'] = [float(np.max(attn)) for attn in attention_arrays]
            attention_info['min_attention'] = [float(np.min(attn)) for attn in attention_arrays]
            attention_info['std_attention'] = [float(np.std(attn)) for attn in attention_arrays]
        
        return attention_info
    
    def _process_feature_maps(self, feature_maps: List[np.ndarray]) -> Dict[str, Any]:
        """Process feature maps for visualization"""
        feature_info = {}
        
        if not feature_maps:
            return feature_info
        
        feature_info['num_maps'] = len(feature_maps)
        feature_info['shapes'] = [feat.shape for feat in feature_maps]
        
        # Calculate statistics
        feature_info['mean_features'] = [float(np.mean(feat)) for feat in feature_maps]
        feature_info['max_features'] = [float(np.max(feat)) for feat in feature_maps]
        feature_info['min_features'] = [float(np.min(feat)) for feat in feature_maps]
        feature_info['std_features'] = [float(np.std(feat)) for feat in feature_maps]
        
        return feature_info
    
    def _collect_architecture_details(self, segformer_model) -> Dict[str, Any]:
        """Collect detailed architecture information"""
        architecture = {}
        
        if segformer_model.model is None:
            return architecture
        
        config = segformer_model.model.config
        
        # Basic architecture info
        architecture['model_type'] = getattr(config, 'model_type', 'Unknown')
        architecture['architectures'] = getattr(config, 'architectures', [])
        
        # Encoder details
        architecture['num_encoder_blocks'] = getattr(config, 'num_encoder_blocks', 'Unknown')
        architecture['hidden_size'] = getattr(config, 'hidden_size', 'Unknown')
        architecture['num_attention_heads'] = getattr(config, 'num_attention_heads', 'Unknown')
        architecture['intermediate_size'] = getattr(config, 'intermediate_size', 'Unknown')
        
        # Patch embedding details
        architecture['patch_size'] = getattr(config, 'patch_size', 'Unknown')
        architecture['stride_size'] = getattr(config, 'stride_size', 'Unknown')
        architecture['in_channels'] = getattr(config, 'in_channels', 'Unknown')
        
        # Decoder details
        architecture['decoder_hidden_size'] = getattr(config, 'decoder_hidden_size', 'Unknown')
        architecture['decoder_intermediate_size'] = getattr(config, 'decoder_intermediate_size', 'Unknown')
        
        # Training details
        architecture['semantic_loss_ignore_index'] = getattr(config, 'semantic_loss_ignore_index', 'Unknown')
        architecture['num_labels'] = getattr(config, 'num_labels', 'Unknown')
        
        return architecture
    
    def _analyze_input_output(self, segmentation_result: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze input and output characteristics"""
        io_analysis = {}
        
        # Input analysis
        if 'input_size' in segmentation_result:
            input_size = segmentation_result['input_size']
            io_analysis['input_resolution'] = input_size
            io_analysis['input_pixels'] = input_size[0] * input_size[1]
        
        # Output analysis
        if 'output_size' in segmentation_result:
            output_size = segmentation_result['output_size']
            io_analysis['output_resolution'] = output_size
            io_analysis['output_pixels'] = output_size[0] * output_size[1]
        
        # Class distribution analysis
        if 'class_distribution' in segmentation_result:
            class_dist = segmentation_result['class_distribution']
            if class_dist:
                total_pixels = sum(class_dist.values())
                io_analysis['total_segmented_pixels'] = total_pixels
                io_analysis['background_pixels'] = class_dist.get('background', 0)
                io_analysis['foreground_pixels'] = total_pixels - io_analysis['background_pixels']
                io_analysis['foreground_ratio'] = io_analysis['foreground_pixels'] / total_pixels if total_pixels > 0 else 0
        
        # Confidence analysis
        if 'confidence_scores' in segmentation_result:
            conf_scores = segmentation_result['confidence_scores']
            io_analysis['confidence_percentiles'] = {
                '25th': float(np.percentile(conf_scores, 25)),
                '50th': float(np.percentile(conf_scores, 50)),
                '75th': float(np.percentile(conf_scores, 75)),
                '90th': float(np.percentile(conf_scores, 90)),
                '95th': float(np.percentile(conf_scores, 95))
            }
        
        return io_analysis
    
    def get_model_complexity_analysis(self, segformer_model) -> Dict[str, Any]:
        """Analyze model complexity"""
        complexity = {}
        
        if segformer_model.model is None:
            return complexity
        
        # Parameter analysis
        total_params = sum(p.numel() for p in segformer_model.model.parameters())
        complexity['total_parameters'] = total_params
        complexity['parameters_millions'] = total_params / 1e6
        
        # Layer analysis
        layer_info = {}
        for name, module in segformer_model.model.named_modules():
            if hasattr(module, 'weight'):
                layer_info[name] = {
                    'parameters': module.weight.numel() if module.weight is not None else 0,
                    'shape': list(module.weight.shape) if module.weight is not None else []
                }
        
        complexity['layer_analysis'] = layer_info
        
        # Memory footprint estimation
        if hasattr(segformer_model.model, 'config'):
            config = segformer_model.model.config
            input_size = getattr(config, 'image_size', (512, 512))
            estimated_memory = self._estimate_memory_footprint(total_params, input_size)
            complexity['estimated_memory_mb'] = estimated_memory
        
        return complexity
    
    def _estimate_memory_footprint(self, num_params: int, input_size: tuple) -> float:
        """Estimate memory footprint in MB"""
        # Parameters memory (assuming float32)
        param_memory = num_params * 4  # 4 bytes per parameter
        
        # Activation memory (rough estimation)
        # This is a simplified calculation
        activation_memory = input_size[0] * input_size[1] * 3 * 4  # RGB channels
        
        # Total memory in MB
        total_memory_mb = (param_memory + activation_memory) / (1024 * 1024)
        
        return total_memory_mb
    
    def generate_debug_report(self, debug_info: Dict[str, Any]) -> str:
        """Generate a text-based debug report"""
        report = []
        report.append("=" * 50)
        report.append("SegFormer Debug Report")
        report.append("=" * 50)
        
        # Model information
        if 'model_info' in debug_info:
            report.append("\n📋 Model Information:")
            model_info = debug_info['model_info']
            for key, value in model_info.items():
                report.append(f"  {key}: {value}")
        
        # Performance metrics
        if 'performance_metrics' in debug_info:
            report.append("\n⚡ Performance Metrics:")
            perf_metrics = debug_info['performance_metrics']
            for key, value in perf_metrics.items():
                if isinstance(value, (int, float)) and value > 1e6:
                    report.append(f"  {key}: {value/1e6:.2f}M")
                else:
                    report.append(f"  {key}: {value}")
        
        # Memory usage
        if 'memory_usage' in debug_info:
            report.append("\n💾 Memory Usage:")
            memory_info = debug_info['memory_usage']
            for key, value in memory_info.items():
                if isinstance(value, int) and value > 1024:
                    report.append(f"  {key}: {value/1024/1024:.2f} MB")
                else:
                    report.append(f"  {key}: {value}")
        
        # Processing details
        if 'processing_details' in debug_info:
            report.append("\n🔧 Processing Details:")
            proc_details = debug_info['processing_details']
            for key, value in proc_details.items():
                report.append(f"  {key}: {value}")
        
        report.append("\n" + "=" * 50)
        
        return "\n".join(report) 