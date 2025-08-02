# SegFormer Semantic Segmentation Application

Advanced semantic segmentation application using SegFormer transformer models with Streamlit interface. This application provides comprehensive visualization and debugging capabilities for understanding SegFormer's internal workings.

## 🚀 プロジェクト概要

このアプリケーションは、SegFormer（Segmentation Transformer）モデルを使用した高度なセマンティックセグメンテーションシステムです。Transformerアーキテクチャに基づくSegFormerの内部動作を詳細に可視化し、デバッグ情報を提供することで、モデルの理解と分析を支援します。

## 📋 目次

- [機能](#機能)
- [SegFormer技術詳細](#segformer技術詳細)
- [ファイル構成](#ファイル構成)
- [プログラムフロー](#プログラムフロー)
- [インストール](#インストール)
- [使用方法](#使用方法)
- [アーキテクチャ](#アーキテクチャ)
- [設定](#設定)
- [デバッグ機能](#デバッグ機能)
- [例](#例)
- [API リファレンス](#api-リファレンス)
- [トラブルシューティング](#トラブルシューティング)
- [貢献](#貢献)
- [ライセンス](#ライセンス)

## 機能

### 🖼️ **SegFormer セグメンテーション**
- 複数のSegFormerモデルサポート（B0-B5）
- ADE20K、Cityscapesデータセット対応
- リアルタイムセグメンテーション処理
- 高精度なセマンティックセグメンテーション

### 🎯 **高度な可視化**
- セグメンテーション結果のオーバーレイ表示
- クラス分布と信頼度分布の可視化
- アテンションマップの可視化
- 特徴マップの可視化

### 🐛 **デバッグ機能**
- モデル内部情報の詳細表示
- アテンションマップの分析
- 特徴マップの分析
- メモリ使用量の監視
- 処理時間の計測

### 📊 **分析機能**
- クラス別ピクセル数統計
- 信頼度スコア分析
- モデル性能指標
- 入力/出力分析

## SegFormer技術詳細

### 🤖 SegFormer (Segmentation Transformer)

SegFormerは、Transformerアーキテクチャに基づく革新的なセマンティックセグメンテーション手法です。[Hugging Face Transformers](https://huggingface.co/docs/transformers/model_doc/segformer)で提供されている公式実装を使用しています。

#### **SegFormerのアーキテクチャ**

SegFormerは以下の主要コンポーネントで構成されています：

1. **Hierarchical Transformer Encoder (Mix Transformer - MiT)**
   - 階層的なTransformerエンコーダー
   - 位置エンコーディングが不要
   - マルチスケール特徴抽出

2. **Lightweight All-MLP Decoder**
   - 軽量なMLPデコーダー
   - 複雑なデコーダーを回避
   - 効率的な特徴融合

#### **SegFormerの仕組み**

##### **1. パッチ埋め込み (Patch Embedding)**
```python
# 画像をパッチに分割
patch_size = config.patch_size  # 通常 4x4 または 7x7
stride_size = config.stride_size  # 通常 4x4 または 4x4

# パッチ埋め込み層
patch_embed = PatchEmbed(
    patch_size=patch_size,
    stride=stride_size,
    in_channels=3,
    embed_dim=hidden_size
)
```

##### **2. 階層的Transformerエンコーダー**
```python
# 複数のTransformerブロック
for i in range(num_encoder_blocks):
    # Self-Attention
    attention_output = MultiHeadAttention(
        query, key, value,
        num_heads=num_attention_heads
    )
    
    # Feed-Forward Network
    ffn_output = MLP(attention_output)
    
    # Layer Normalization
    output = LayerNorm(ffn_output)
```

##### **3. MLPデコーダー**
```python
# 軽量なMLPデコーダー
decoder = SegformerMLP(
    input_dim=hidden_size,
    hidden_dim=decoder_hidden_size,
    output_dim=num_classes
)
```

#### **使用モデル**

| モデル | パラメータ数 | 入力サイズ | データセット | mIoU |
|--------|-------------|------------|-------------|------|
| SegFormer-B0 | 3.7M | 512x512 | ADE20K | 37.4% |
| SegFormer-B1 | 13.7M | 512x512 | ADE20K | 42.2% |
| SegFormer-B2 | 27.4M | 512x512 | ADE20K | 47.5% |
| SegFormer-B3 | 47.3M | 512x512 | ADE20K | 50.1% |
| SegFormer-B4 | 64.1M | 512x512 | ADE20K | 51.1% |
| SegFormer-B5 | 84.7M | 512x512 | ADE20K | 51.8% |

#### **SegFormerの特徴**

1. **位置エンコーディング不要**
   - 階層的設計により位置エンコーディングが不要
   - 異なる解像度でのテストが容易

2. **効率的なアーキテクチャ**
   - 軽量なMLPデコーダー
   - 複雑なデコーダーを回避
   - 高速な推論

3. **マルチスケール特徴**
   - 階層的な特徴抽出
   - 異なるスケールの物体を検出
   - 高精度なセグメンテーション

#### **セグメンテーション処理フロー**

```python
def segment_image(self, image: Image.Image) -> Dict[str, Any]:
    # 1. 画像の前処理
    inputs = self.processor(images=image, return_tensors="pt")
    
    # 2. モデル推論
    with torch.no_grad():
        outputs = self.model(**inputs)
        logits = outputs.logits
    
    # 3. 後処理
    upsampled_logits = torch.nn.functional.interpolate(
        logits, 
        size=image.size[::-1],
        mode="bilinear", 
        align_corners=False
    )
    
    # 4. 予測
    pred_seg = upsampled_logits.argmax(dim=1)[0]
    
    # 5. 信頼度計算
    probabilities = torch.nn.functional.softmax(upsampled_logits, dim=1)
    confidence_scores = probabilities.max(dim=1)[0][0]
    
    return {
        'segmentation_map': pred_seg,
        'confidence_scores': confidence_scores,
        'logits': logits
    }
```

## ファイル構成

### 📁 プロジェクト構造

```
segformer_app/
├── app.py                    # メインStreamlitアプリケーション
├── segformer_model.py        # SegFormerモデル管理
├── image_processor.py        # 画像処理モジュール
├── visualization_manager.py  # 可視化管理
├── debug_manager.py          # デバッグ管理
├── pyproject.toml           # プロジェクト設定
├── README.md                # プロジェクトドキュメント
└── .venv/                   # 仮想環境
```

### 📄 ファイル詳細説明

#### `app.py` - メインアプリケーション
- **役割**: Streamlit Webアプリケーションのメインエントリーポイント
- **機能**:
  - ユーザーインターフェースの構築
  - タブベースのナビゲーション
  - セッション状態の管理
  - ワークフローの制御

#### `segformer_model.py` - SegFormerモデル管理
- **役割**: SegFormerモデルの管理とセグメンテーション処理
- **主要クラス**: `SegFormerModel`
- **機能**:
  - 複数のSegFormerモデルのサポート
  - セグメンテーション処理の実行
  - アテンションマップと特徴マップの取得
  - モデル情報の取得

#### `image_processor.py` - 画像処理
- **役割**: 画像の前処理と後処理
- **主要クラス**: `ImageProcessor`
- **機能**:
  - 画像の前処理と正規化
  - 画像の拡張とフィルタリング
  - オーバーレイ作成
  - 画像統計の計算

#### `visualization_manager.py` - 可視化管理
- **役割**: 可視化機能の管理
- **主要クラス**: `VisualizationManager`
- **機能**:
  - セグメンテーション結果の可視化
  - アテンションマップの可視化
  - 特徴マップの可視化
  - 統計情報の可視化

#### `debug_manager.py` - デバッグ管理
- **役割**: デバッグ情報の収集と管理
- **主要クラス**: `DebugManager`
- **機能**:
  - モデル内部情報の収集
  - パフォーマンス指標の計算
  - メモリ使用量の監視
  - デバッグレポートの生成

## プログラムフロー

### 🔄 メインプロセスフロー

```mermaid
graph TD
    A[アプリケーション起動] --> B[モデル選択]
    B --> C[モデル読み込み]
    C --> D[画像アップロード]
    D --> E[画像前処理]
    E --> F[SegFormer推論]
    F --> G[後処理]
    G --> H[結果可視化]
    H --> I[デバッグ情報収集]
    I --> J[分析・評価]
    
    F --> F1[パッチ埋め込み]
    F --> F2[Transformerエンコーダー]
    F --> F3[MLPデコーダー]
    F --> F4[アテンションマップ取得]
    F --> F5[特徴マップ取得]
    
    H --> H1[セグメンテーション可視化]
    H --> H2[オーバーレイ作成]
    H --> H3[統計情報表示]
    
    I --> I1[モデル情報収集]
    I --> I2[パフォーマンス計測]
    I --> I3[メモリ使用量監視]
```

### 📊 データフロー詳細

#### 1. モデル読み込みフェーズ
```python
def load_model(self, model_name: str) -> bool:
    # プロセッサーの読み込み
    self.processor = SegformerImageProcessor.from_pretrained(model_name)
    
    # モデルの読み込み
    self.model = SegformerForSemanticSegmentation.from_pretrained(model_name)
    self.model.to(self.device)
    self.model.eval()
    
    # フックの登録
    self._register_hooks()
```

#### 2. 画像前処理フェーズ
```python
def preprocess_image(self, image: Image.Image) -> Image.Image:
    # RGB変換
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # リサイズ（必要に応じて）
    if target_size is not None:
        image = image.resize(target_size, Image.Resampling.LANCZOS)
    
    return image
```

#### 3. SegFormer推論フェーズ
```python
def segment_image(self, image: Image.Image) -> Dict[str, Any]:
    # 入力準備
    inputs = self.processor(images=image, return_tensors="pt")
    inputs = {k: v.to(self.device) for k, v in inputs.items()}
    
    # 推論実行
    with torch.no_grad():
        outputs = self.model(**inputs)
        logits = outputs.logits
    
    # 後処理
    upsampled_logits = torch.nn.functional.interpolate(
        logits, 
        size=image.size[::-1],
        mode="bilinear", 
        align_corners=False
    )
    
    return upsampled_logits
```

#### 4. 可視化フェーズ
```python
def create_visualizations(self):
    # セグメンテーション結果
    segmentation_map = self._create_segmentation_map(pred_seg)
    
    # オーバーレイ作成
    overlay_image = self.create_overlay(original_image, segmentation_map)
    
    # 統計情報
    class_distribution = self._get_class_distribution(pred_seg)
    confidence_distribution = self._analyze_confidence(confidence_scores)
```

#### 5. デバッグ情報収集フェーズ
```python
def collect_debug_info(self):
    # モデル情報
    model_info = self.segformer_model.get_model_info()
    
    # パフォーマンス指標
    performance_metrics = self._collect_performance_metrics()
    
    # メモリ使用量
    memory_usage = self._collect_memory_usage()
    
    # アテンションマップ
    attention_maps = self.segformer_model.get_attention_maps()
    
    # 特徴マップ
    feature_maps = self.segformer_model.get_feature_maps()
```

## インストール

### Prerequisites
- Python 3.8 or higher
- uv package manager (recommended)

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd segformer_app

# Install dependencies using uv
uv sync

# Activate virtual environment
source .venv/bin/activate

# Run the application
uv run streamlit run app.py
```

### Alternative Installation
```bash
# Using pip
pip install -e .

# Run the application
streamlit run app.py
```

## 使用方法

### 1. モデル選択
サイドバーからSegFormerモデルを選択：
- **SegFormer-B0**: 軽量で高速（3.7Mパラメータ）
- **SegFormer-B1**: バランス型（13.7Mパラメータ）
- **SegFormer-B2**: 高精度（27.4Mパラメータ）
- **SegFormer-B3**: 最高精度（47.3Mパラメータ）
- **SegFormer-B4**: 研究用途（64.1Mパラメータ）
- **SegFormer-B5**: 最大精度（84.7Mパラメータ）

### 2. 画像アップロード
- **ファイルアップロード**: ローカル画像ファイルをアップロード
- **サンプル画像**: 事前に用意されたサンプル画像を使用

### 3. セグメンテーション実行
- 信頼度閾値の調整
- オーバーレイ表示の設定
- セグメンテーション処理の実行

### 4. 結果分析
- セグメンテーション結果の可視化
- クラス分布の分析
- 信頼度分布の分析
- 統計情報の表示

### 5. デバッグ情報
- モデル内部情報の表示
- アテンションマップの可視化
- 特徴マップの可視化
- メモリ使用量の監視

## アーキテクチャ

### Core Modules

#### `app.py`
Main Streamlit application with UI components and workflow management.

#### `segformer_model.py`
SegFormer model management:
- Model loading and initialization
- Segmentation inference
- Attention and feature map extraction
- Model information retrieval

#### `image_processor.py`
Image processing utilities:
- Image preprocessing and normalization
- Image enhancement and filtering
- Overlay creation
- Image statistics calculation

#### `visualization_manager.py`
Visualization management:
- Segmentation result visualization
- Attention map visualization
- Feature map visualization
- Statistical information visualization

#### `debug_manager.py`
Debug information management:
- Model internal information collection
- Performance metrics calculation
- Memory usage monitoring
- Debug report generation

## 設定

### SegFormer Models
- **ADE20K Models**: 150クラスのセマンティックセグメンテーション
- **Cityscapes Models**: 19クラスの都市風景セグメンテーション

### Processing Options
- **Confidence Threshold**: 0.0-1.0（信頼度閾値）
- **Overlay Alpha**: 0.0-1.0（オーバーレイ透明度）
- **Show Overlay**: オーバーレイ表示の有効/無効

### Debug Options
- **Show Attention Maps**: アテンションマップ表示
- **Show Feature Maps**: 特徴マップ表示
- **Show Model Info**: モデル情報表示

## デバッグ機能

### 🔍 モデル内部情報

#### アテンションマップ
- 各Transformer層のアテンション重み
- マルチヘッドアテンションの可視化
- アテンション分布の統計情報

#### 特徴マップ
- 各層の特徴マップ
- 特徴の活性化パターン
- 特徴マップの統計情報

#### モデル情報
- パラメータ数と構造
- アーキテクチャ詳細
- デバイス情報

### 📊 パフォーマンス監視

#### メモリ使用量
- システムメモリ使用量
- GPUメモリ使用量
- プロセスメモリ使用量

#### 処理時間
- モデル読み込み時間
- 推論時間
- 後処理時間

#### 統計情報
- 入力/出力サイズ
- 検出クラス数
- 信頼度統計

## 例

### サンプル画像

#### 都市風景
```
- 建物、道路、車両の検出
- 都市インフラのセグメンテーション
- 交通シーンの分析
```

#### 室内シーン
```
- 家具、家電の検出
- 部屋のレイアウト分析
- インテリア要素の識別
```

#### 自然風景
```
- 植物、地形の検出
- 自然環境の分析
- 景観要素の識別
```

## API リファレンス

### SegFormerModel
```python
model = SegFormerModel()
success = model.load_model("nvidia/segformer-b0-finetuned-ade-512-512")
result = model.segment_image(image, confidence_threshold=0.5)
model_info = model.get_model_info()
```

### ImageProcessor
```python
processor = ImageProcessor()
processed_image = processor.preprocess_image(image)
overlay = processor.create_overlay(original, segmentation, alpha=0.6)
stats = processor.get_image_statistics(image)
```

### VisualizationManager
```python
viz = VisualizationManager()
overlay = viz.create_overlay(original_image, segmentation_map)
fig = viz.create_class_distribution_plot(class_distribution)
fig = viz.create_attention_maps_plot(attention_maps)
```

### DebugManager
```python
debug = DebugManager()
debug_info = debug.collect_debug_info(segformer_model, result)
report = debug.generate_debug_report(debug_info)
```

## トラブルシューティング

### Common Issues

#### Model Loading Errors
- インターネット接続の確認
- ディスク容量の確認
- CUDAインストールの確認

#### Memory Issues
- より小さなモデル（B0、B1）の使用
- 画像サイズの縮小
- GPUメモリの監視

#### Performance Issues
- GPUアクセラレーションの確認
- バッチサイズの調整
- モデルサイズの最適化

### Performance Tips
- GPU使用時の高速化
- 適切なモデルサイズの選択
- 画像サイズの最適化
- メモリ使用量の監視

## 貢献

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## ライセンス

This project is licensed under the MIT License - see the LICENSE file for details.

## 参考文献

- [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203)
- [Hugging Face SegFormer Documentation](https://huggingface.co/docs/transformers/model_doc/segformer)
- [SegFormer GitHub Repository](https://github.com/NVlabs/SegFormer)

## Citation

If you use this application in your research, please cite:

```bibtex
@article{xie2021segformer,
  title={SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers},
  author={Xie, Enze and Wang, Wenhai and Yu, Zhiding and Anandkumar, Anima and Alvarez, Jose M and Luo, Ping},
  journal={Advances in Neural Information Processing Systems},
  volume={34},
  pages={12077--12090},
  year={2021}
}
```

## Acknowledgments

- [NVIDIA Research](https://github.com/NVlabs/SegFormer) for the original SegFormer implementation
- [Hugging Face](https://huggingface.co/) for the Transformers library
- [Streamlit](https://streamlit.io/) for the web interface
- [Plotly](https://plotly.com/) for interactive visualizations 