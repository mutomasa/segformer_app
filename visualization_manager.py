"""
Visualization Manager Module
Handles visualization of segmentation results, attention maps, and feature maps.
"""

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from PIL import Image
import cv2
from typing import Dict, List, Any, Optional, Tuple
import streamlit as st


class VisualizationManager:
    """Visualization manager for SegFormer results"""
    
    def __init__(self):
        """Initialize the visualization manager"""
        # Set matplotlib style
        plt.style.use('default')
        
        # Color palette for plots
        self.color_palette = px.colors.qualitative.Set3
    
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
    
    def create_class_distribution_plot(self, class_distribution: Dict[str, int]) -> go.Figure:
        """
        Create a bar plot showing class distribution
        
        Args:
            class_distribution: Dictionary mapping class names to pixel counts
            
        Returns:
            Plotly figure
        """
        # Sort by pixel count
        sorted_items = sorted(class_distribution.items(), key=lambda x: x[1], reverse=True)
        
        # Take top 20 classes for better visualization
        if len(sorted_items) > 20:
            sorted_items = sorted_items[:20]
        
        class_names, pixel_counts = zip(*sorted_items)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(class_names),
                y=list(pixel_counts),
                marker_color=self.color_palette[:len(class_names)],
                text=[f"{count:,}" for count in pixel_counts],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="クラス別ピクセル数分布",
            xaxis_title="クラス",
            yaxis_title="ピクセル数",
            xaxis_tickangle=-45,
            height=500,
            showlegend=False
        )
        
        return fig
    
    def create_confidence_distribution_plot(self, confidence_scores: np.ndarray) -> go.Figure:
        """
        Create a histogram showing confidence score distribution
        
        Args:
            confidence_scores: Array of confidence scores
            
        Returns:
            Plotly figure
        """
        fig = go.Figure(data=[
            go.Histogram(
                x=confidence_scores.flatten(),
                nbinsx=50,
                marker_color='lightblue',
                opacity=0.7
            )
        ])
        
        fig.update_layout(
            title="信頼度スコア分布",
            xaxis_title="信頼度スコア",
            yaxis_title="頻度",
            height=400,
            showlegend=False
        )
        
        # Add vertical line for mean
        mean_confidence = np.mean(confidence_scores)
        fig.add_vline(
            x=mean_confidence, 
            line_dash="dash", 
            line_color="red",
            annotation_text=f"平均: {mean_confidence:.3f}"
        )
        
        return fig
    
    def create_attention_maps_plot(self, attention_maps: List[Any]) -> go.Figure:
        """
        Create a plot showing attention maps
        
        Args:
            attention_maps: List of attention maps
            
        Returns:
            Plotly figure
        """
        if not attention_maps:
            # Create empty figure
            fig = go.Figure()
            fig.add_annotation(
                text="アテンションマップが利用できません",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        # Convert attention maps to numpy arrays
        attention_arrays = []
        for attn in attention_maps:
            if hasattr(attn, 'cpu'):
                attn = attn.cpu().numpy()
            if isinstance(attn, np.ndarray):
                attention_arrays.append(attn)
        
        if not attention_arrays:
            # Create empty figure
            fig = go.Figure()
            fig.add_annotation(
                text="アテンションマップが利用できません",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        # Create subplots
        n_maps = min(len(attention_arrays), 4)  # Show max 4 maps
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f"アテンションマップ {i+1}" for i in range(n_maps)]
        )
        
        for i in range(n_maps):
            attn_map = attention_arrays[i]
            
            # Take mean across attention heads if multiple heads
            if len(attn_map.shape) > 2:
                attn_map = np.mean(attn_map, axis=0)
            
            # Normalize for visualization
            attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
            
            row = (i // 2) + 1
            col = (i % 2) + 1
            
            fig.add_trace(
                go.Heatmap(
                    z=attn_map,
                    colorscale='Viridis',
                    showscale=False
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title="アテンションマップ可視化",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def create_feature_maps_plot(self, feature_maps: List[np.ndarray]) -> go.Figure:
        """
        Create a plot showing feature maps
        
        Args:
            feature_maps: List of feature maps
            
        Returns:
            Plotly figure
        """
        if not feature_maps:
            # Create empty figure
            fig = go.Figure()
            fig.add_annotation(
                text="特徴マップが利用できません",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        # Create subplots
        n_maps = min(len(feature_maps), 4)  # Show max 4 maps
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f"特徴マップ {i+1}" for i in range(n_maps)]
        )
        
        for i in range(n_maps):
            feat_map = feature_maps[i]
            
            # Take mean across channels if multiple channels
            if len(feat_map.shape) > 2:
                feat_map = np.mean(feat_map, axis=0)
            
            # Normalize for visualization
            feat_map = (feat_map - feat_map.min()) / (feat_map.max() - feat_map.min() + 1e-8)
            
            row = (i // 2) + 1
            col = (i % 2) + 1
            
            fig.add_trace(
                go.Heatmap(
                    z=feat_map,
                    colorscale='Plasma',
                    showscale=False
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title="特徴マップ可視化",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def create_segmentation_comparison(
        self, 
        original_image: Image.Image, 
        segmentation_map: Image.Image,
        overlay_image: Image.Image
    ) -> go.Figure:
        """
        Create a comparison plot showing original, segmentation, and overlay
        
        Args:
            original_image: Original PIL Image
            segmentation_map: Segmentation map PIL Image
            overlay_image: Overlay PIL Image
            
        Returns:
            Plotly figure
        """
        # Convert images to numpy arrays
        original_array = np.array(original_image)
        seg_array = np.array(segmentation_map)
        overlay_array = np.array(overlay_image)
        
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=["元画像", "セグメンテーション", "オーバーレイ"]
        )
        
        # Original image
        fig.add_trace(
            go.Image(z=original_array),
            row=1, col=1
        )
        
        # Segmentation map
        fig.add_trace(
            go.Image(z=seg_array),
            row=1, col=2
        )
        
        # Overlay
        fig.add_trace(
            go.Image(z=overlay_array),
            row=1, col=3
        )
        
        fig.update_layout(
            title="セグメンテーション結果比較",
            height=400,
            showlegend=False
        )
        
        return fig
    
    def create_performance_metrics_plot(self, metrics: Dict[str, float]) -> go.Figure:
        """
        Create a radar plot showing performance metrics
        
        Args:
            metrics: Dictionary of performance metrics
            
        Returns:
            Plotly figure
        """
        categories = list(metrics.keys())
        values = list(metrics.values())
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name='性能指標'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max(values) * 1.1]
                )),
            showlegend=False,
            title="性能指標レーダーチャート"
        )
        
        return fig
    
    def create_model_architecture_diagram(self, model_info: Dict[str, Any]) -> go.Figure:
        """
        Create a diagram showing model architecture information
        
        Args:
            model_info: Dictionary containing model information
            
        Returns:
            Plotly figure
        """
        # Create a simple architecture diagram
        fig = go.Figure()
        
        # Add model components as text annotations
        components = [
            ("入力画像", 0.5, 0.9),
            ("SegFormer Encoder", 0.5, 0.7),
            ("Hierarchical Transformer", 0.5, 0.5),
            ("MLP Decoder", 0.5, 0.3),
            ("セグメンテーション出力", 0.5, 0.1)
        ]
        
        for name, x, y in components:
            fig.add_annotation(
                text=name,
                x=x, y=y,
                xref="paper", yref="paper",
                showarrow=False,
                font=dict(size=14, color="black"),
                bgcolor="lightblue",
                bordercolor="black",
                borderwidth=1
            )
        
        # Add arrows
        arrows = [
            (0.5, 0.85, 0.5, 0.75),
            (0.5, 0.65, 0.5, 0.55),
            (0.5, 0.45, 0.5, 0.35),
            (0.5, 0.25, 0.5, 0.15)
        ]
        
        for x1, y1, x2, y2 in arrows:
            fig.add_annotation(
                text="",
                x=x1, y=y1,
                xref="paper", yref="paper",
                ax=x2, ay=y2,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=2,
                arrowcolor="black"
            )
        
        fig.update_layout(
            title="SegFormer アーキテクチャ",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=500,
            showlegend=False
        )
        
        return fig
    
    def create_color_legend(self, class_names: List[str], colors: List[Tuple[int, int, int]]) -> go.Figure:
        """
        Create a color legend for segmentation classes
        
        Args:
            class_names: List of class names
            colors: List of RGB color tuples
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        for i, (class_name, color) in enumerate(zip(class_names, colors)):
            fig.add_trace(go.Bar(
                x=[class_name],
                y=[1],
                marker_color=f'rgb({color[0]}, {color[1]}, {color[2]})',
                showlegend=False,
                name=class_name
            ))
        
        fig.update_layout(
            title="クラス色凡例",
            xaxis_title="クラス",
            height=300,
            showlegend=False
        )
        
        return fig 