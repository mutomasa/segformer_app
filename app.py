"""
SegFormer Semantic Segmentation Application
Streamlit-based web application for semantic segmentation using SegFormer models.
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import cv2
from typing import List, Dict, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from segformer_model import SegFormerModel
from image_processor import ImageProcessor
from clap_app.visualization_manager import VisualizationManager
from debug_manager import DebugManager

# Page configuration
st.set_page_config(
    page_title="SegFormer Semantic Segmentation",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #5a6fd8 0%, #6a4190 100%);
    }
    .debug-info {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #007bff;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


class SegFormerApp:
    """SegFormer Semantic Segmentation Application"""
    
    def __init__(self):
        """Initialize the application"""
        self.segformer_model = SegFormerModel()
        self.image_processor = ImageProcessor()
        self.visualization_manager = VisualizationManager()
        self.debug_manager = DebugManager()
        
        # Initialize session state
        if 'model_loaded' not in st.session_state:
            st.session_state.model_loaded = False
        if 'current_image' not in st.session_state:
            st.session_state.current_image = None
        if 'segmentation_result' not in st.session_state:
            st.session_state.segmentation_result = None
        if 'debug_info' not in st.session_state:
            st.session_state.debug_info = {}
    
    def run(self):
        """Run the application"""
        self._display_header()
        self._display_sidebar()
        self._display_main_content()
    
    def _display_header(self):
        """Display the application header"""
        st.markdown("""
        <div class="main-header">
            <h1>🖼️ SegFormer Semantic Segmentation</h1>
            <p>Advanced semantic segmentation using SegFormer transformer models</p>
        </div>
        """, unsafe_allow_html=True)
    
    def _display_sidebar(self):
        """Display the sidebar with configuration options"""
        st.sidebar.title("⚙️ 設定")
        
        # Model selection
        st.sidebar.subheader("モデル選択")
        model_options = {
            "SegFormer-B0 (ADE20K)": "nvidia/segformer-b0-finetuned-ade-512-512",
            "SegFormer-B1 (ADE20K)": "nvidia/segformer-b1-finetuned-ade-512-512",
            "SegFormer-B2 (ADE20K)": "nvidia/segformer-b2-finetuned-ade-512-512",
            "SegFormer-B3 (ADE20K)": "nvidia/segformer-b3-finetuned-ade-512-512",
            "SegFormer-B4 (ADE20K)": "nvidia/segformer-b4-finetuned-ade-512-512",
            "SegFormer-B5 (ADE20K)": "nvidia/segformer-b5-finetuned-ade-512-512",
            "SegFormer-B0 (Cityscapes)": "nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
            "SegFormer-B1 (Cityscapes)": "nvidia/segformer-b1-finetuned-cityscapes-1024-1024",
            "SegFormer-B2 (Cityscapes)": "nvidia/segformer-b2-finetuned-cityscapes-1024-1024",
            "SegFormer-B3 (Cityscapes)": "nvidia/segformer-b3-finetuned-cityscapes-1024-1024",
            "SegFormer-B4 (Cityscapes)": "nvidia/segformer-b4-finetuned-cityscapes-1024-1024",
            "SegFormer-B5 (Cityscapes)": "nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
        }
        
        selected_model = st.sidebar.selectbox(
            "SegFormerモデルを選択",
            list(model_options.keys()),
            index=0
        )
        
        if st.sidebar.button("🔄 モデルを読み込み"):
            with st.spinner("モデルを読み込み中..."):
                success = self.segformer_model.load_model(model_options[selected_model])
                if success:
                    st.session_state.model_loaded = True
                    st.success("✅ モデルの読み込みが完了しました！")
                else:
                    st.error("❌ モデルの読み込みに失敗しました。")
        
        # Processing options
        st.sidebar.subheader("処理オプション")
        st.session_state.confidence_threshold = st.sidebar.slider(
            "信頼度閾値", 0.0, 1.0, 0.5, 0.1
        )
        
        st.session_state.show_overlay = st.sidebar.checkbox(
            "オーバーレイ表示", value=True
        )
        
        st.session_state.overlay_alpha = st.sidebar.slider(
            "オーバーレイ透明度", 0.0, 1.0, 0.6, 0.1
        )
        
        # Debug options
        st.sidebar.subheader("デバッグオプション")
        st.session_state.show_attention_maps = st.sidebar.checkbox(
            "アテンションマップ表示", value=False
        )
        
        st.session_state.show_feature_maps = st.sidebar.checkbox(
            "特徴マップ表示", value=False
        )
        
        st.session_state.show_model_info = st.sidebar.checkbox(
            "モデル情報表示", value=True
        )
    
    def _display_main_content(self):
        """Display the main content area"""
        # Create tabs
        tab1, tab2, tab3, tab4 = st.tabs([
            "📷 画像アップロード", 
            "🔍 セグメンテーション", 
            "📊 結果分析", 
            "🐛 デバッグ情報"
        ])
        
        with tab1:
            self._display_upload_tab()
        
        with tab2:
            self._display_segmentation_tab()
        
        with tab3:
            self._display_analysis_tab()
        
        with tab4:
            self._display_debug_tab()
    
    def _display_upload_tab(self):
        """Display the image upload tab"""
        st.header("📷 画像アップロード")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("画像をアップロード")
            
            # File uploader
            uploaded_file = st.file_uploader(
                "画像ファイルを選択",
                type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
                help="サポート形式: PNG, JPG, JPEG, BMP, TIFF"
            )
            
            if uploaded_file is not None:
                # Load and display image
                image = Image.open(uploaded_file)
                st.session_state.current_image = image
                
                st.image(image, caption="アップロードされた画像", use_column_width=True)
                
                # Image information
                st.subheader("画像情報")
                st.write(f"**サイズ:** {image.size[0]} x {image.size[1]} ピクセル")
                st.write(f"**モード:** {image.mode}")
                st.write(f"**ファイルサイズ:** {uploaded_file.size / 1024:.1f} KB")
        
        with col2:
            st.subheader("サンプル画像")
            
            # Sample images
            sample_images = {
                "都市風景": "https://images.unsplash.com/photo-1449824913935-59a10b8d2000?w=400",
                "室内": "https://images.unsplash.com/photo-1586023492125-27b2c045efd7?w=400",
                "自然風景": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=400"
            }
            
            selected_sample = st.selectbox("サンプル画像を選択", list(sample_images.keys()))
            
            if st.button("サンプル画像を読み込み"):
                import requests
                from io import BytesIO
                
                try:
                    response = requests.get(sample_images[selected_sample])
                    image = Image.open(BytesIO(response.content))
                    st.session_state.current_image = image
                    st.image(image, caption=f"サンプル画像: {selected_sample}", use_column_width=True)
                except Exception as e:
                    st.error(f"サンプル画像の読み込みに失敗しました: {str(e)}")
    
    def _display_segmentation_tab(self):
        """Display the segmentation tab"""
        st.header("🔍 セグメンテーション")
        
        if not st.session_state.model_loaded:
            st.warning("⚠️ まずサイドバーでモデルを読み込んでください。")
            return
        
        if st.session_state.current_image is None:
            st.warning("⚠️ まず画像をアップロードしてください。")
            return
        
        # Process button
        if st.button("🚀 セグメンテーション実行", type="primary"):
            with st.spinner("セグメンテーション処理中..."):
                try:
                    # Perform segmentation
                    result = self.segformer_model.segment_image(
                        st.session_state.current_image,
                        confidence_threshold=st.session_state.confidence_threshold
                    )
                    
                    st.session_state.segmentation_result = result
                    
                    # Store debug information
                    st.session_state.debug_info = self.debug_manager.collect_debug_info(
                        self.segformer_model, result
                    )
                    
                    st.success("✅ セグメンテーションが完了しました！")
                    
                except Exception as e:
                    st.error(f"❌ セグメンテーション処理に失敗しました: {str(e)}")
        
        # Display results
        if st.session_state.segmentation_result is not None:
            self._display_segmentation_results()
    
    def _display_segmentation_results(self):
        """Display segmentation results"""
        result = st.session_state.segmentation_result
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("元画像")
            st.image(st.session_state.current_image, use_column_width=True)
        
        with col2:
            st.subheader("セグメンテーション結果")
            
            # Create overlay if requested
            if st.session_state.show_overlay:
                overlay_image = self.visualization_manager.create_overlay(
                    st.session_state.current_image,
                    result['segmentation_map'],
                    alpha=st.session_state.overlay_alpha
                )
                st.image(overlay_image, use_column_width=True)
            else:
                st.image(result['segmentation_map'], use_column_width=True)
        
        # Segmentation statistics
        st.subheader("セグメンテーション統計")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("検出クラス数", len(result['detected_classes']))
        
        with col2:
            st.metric("平均信頼度", f"{result['average_confidence']:.3f}")
        
        with col3:
            st.metric("処理時間", f"{result['processing_time']:.2f}s")
        
        with col4:
            st.metric("画像サイズ", f"{result['image_size'][0]}x{result['image_size'][1]}")
        
        # Detected classes
        if result['detected_classes']:
            st.subheader("検出されたクラス")
            
            for class_name, confidence in result['detected_classes']:
                st.write(f"• **{class_name}**: {confidence:.3f}")
    
    def _display_analysis_tab(self):
        """Display the analysis tab"""
        st.header("📊 結果分析")
        
        if st.session_state.segmentation_result is None:
            st.warning("⚠️ まずセグメンテーションを実行してください。")
            return
        
        result = st.session_state.segmentation_result
        
        # Class distribution
        st.subheader("クラス分布")
        
        if result['class_distribution']:
            fig = self.visualization_manager.create_class_distribution_plot(
                result['class_distribution']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Confidence distribution
        st.subheader("信頼度分布")
        
        if result['confidence_scores']:
            fig = self.visualization_manager.create_confidence_distribution_plot(
                result['confidence_scores']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed analysis
        st.subheader("詳細分析")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.write("**処理情報:**")
            st.write(f"• モデル: {result['model_name']}")
            st.write(f"• 入力サイズ: {result['input_size']}")
            st.write(f"• 出力サイズ: {result['output_size']}")
            st.write(f"• 処理時間: {result['processing_time']:.3f}秒")
        
        with col2:
            st.write("**性能指標:**")
            st.write(f"• 平均信頼度: {result['average_confidence']:.3f}")
            st.write(f"• 最大信頼度: {result['max_confidence']:.3f}")
            st.write(f"• 最小信頼度: {result['min_confidence']:.3f}")
            st.write(f"• 検出クラス数: {len(result['detected_classes'])}")
    
    def _display_debug_tab(self):
        """Display the debug tab"""
        st.header("🐛 デバッグ情報")
        
        if not st.session_state.model_loaded:
            st.warning("⚠️ まずモデルを読み込んでください。")
            return
        
        # Model information
        if st.session_state.show_model_info:
            st.subheader("モデル情報")
            
            model_info = self.segformer_model.get_model_info()
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.write("**基本情報:**")
                st.write(f"• モデル名: {model_info['model_name']}")
                st.write(f"• アーキテクチャ: {model_info['architecture']}")
                st.write(f"• パラメータ数: {model_info['num_parameters']:,}")
                st.write(f"• 入力サイズ: {model_info['input_size']}")
            
            with col2:
                st.write("**設定情報:**")
                st.write(f"• クラス数: {model_info['num_classes']}")
                st.write(f"• 隠れ層サイズ: {model_info['hidden_size']}")
                st.write(f"• アテンションヘッド数: {model_info['num_attention_heads']}")
                st.write(f"• レイヤー数: {model_info['num_layers']}")
        
        # Debug information from segmentation
        if st.session_state.debug_info:
            st.subheader("セグメンテーション詳細")
            
            debug_info = st.session_state.debug_info
            
            # Attention maps
            if st.session_state.show_attention_maps and 'attention_maps' in debug_info:
                st.write("**アテンションマップ:**")
                
                attention_maps = debug_info['attention_maps']
                if len(attention_maps) > 0:
                    # Display first few attention maps
                    fig = self.visualization_manager.create_attention_maps_plot(
                        attention_maps[:4]  # Show first 4 maps
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Feature maps
            if st.session_state.show_feature_maps and 'feature_maps' in debug_info:
                st.write("**特徴マップ:**")
                
                feature_maps = debug_info['feature_maps']
                if len(feature_maps) > 0:
                    # Display feature maps
                    fig = self.visualization_manager.create_feature_maps_plot(
                        feature_maps[:4]  # Show first 4 maps
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Processing details
            if 'processing_details' in debug_info:
                st.write("**処理詳細:**")
                
                details = debug_info['processing_details']
                st.json(details)
        
        # Memory usage
        st.subheader("メモリ使用量")
        
        import psutil
        import torch
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**システムメモリ:**")
            memory = psutil.virtual_memory()
            st.write(f"• 使用中: {memory.used / 1024**3:.1f} GB")
            st.write(f"• 利用可能: {memory.available / 1024**3:.1f} GB")
            st.write(f"• 使用率: {memory.percent:.1f}%")
        
        with col2:
            st.write("**GPUメモリ:**")
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_stats()
                st.write(f"• 割り当て済み: {gpu_memory['allocated_bytes.all.current'] / 1024**3:.1f} GB")
                st.write(f"• キャッシュ: {gpu_memory['reserved_bytes.all.current'] / 1024**3:.1f} GB")
                st.write(f"• 最大使用: {gpu_memory['allocated_bytes.all.peak'] / 1024**3:.1f} GB")
            else:
                st.write("• GPU は利用できません")


def main():
    """Main function"""
    app = SegFormerApp()
    app.run()


if __name__ == "__main__":
    main() 