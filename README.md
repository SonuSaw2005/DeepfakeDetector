# 🧠 Deepfake Detection System

A state-of-the-art deepfake detection system built with PyTorch and EfficientNet-B0, featuring a user-friendly web interface for real-time image and video analysis.

## ⚙️ Created By

- 👨‍💻 [sonu saw](sonusaw2005/DeepfakeDetector)


---

## 🌟 Features

- **Deep Learning Model**: EfficientNet-B0 architecture fine-tuned for deepfake detection
- **Deep-Learning Face Detection**: High-speed OpenCV YuNet ONNX face localization with bounding box overlays
- **Multi-Mode Inference**: Choose between Full-Image, Face-Only, or Combined dual-path inference
- **Calibrated Decision & Inconclusive Zone**: 5-tier confidence classification with an explicit inconclusive margin to prevent borderline false positives
- **Multi-format Support**: Analyze both images (.jpg, .jpeg, .png) and videos (.mp4, .mov, .avi)
- **Modern Web Interfaces**:
  - **Streamlit** (`streamlit_app.py`): Full-featured dashboard optimized for Streamlit Community Cloud deployment
  - **Gradio** (`app.py` / `web-app.py`): Interactive UI compatible with Hugging Face Spaces and local evaluation
- **Video Temporal Aggregation**: Multi-frame sampling (4–32 frames) with robust median/mean probability aggregation, anomaly variance tracking, and sampled frame timeline
- **Live Benchmarks & Architectural Documentation**: Embedded interactive validation metrics and pipeline diagram tabs

## 📐 System Architecture

For detailed system architecture diagrams, data flow, and component interactions, see [ARCHITECTURE.md](ARCHITECTURE.md).

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, but recommended for training)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/TRahulsingh/DeepfakeDetector.git
   cd DeepfakeDetector
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download a pre-trained model** (or train your own):
   - Place your model file as `models/best_model-v3.pt`

### Usage

#### 🌐 Streamlit Dashboard (Recommended)

Launch the modern multi-tab Streamlit application:

```bash
streamlit run streamlit_app.py
```

The Streamlit app will automatically open in your browser (`http://localhost:8501`) featuring:
- **🖼️ Image Analysis**: Drag & drop image upload, face detection preview with bounding boxes, real/fake probability gauges, calibrated decision thresholds, and reliability metadata.
- **🎥 Video Analysis**: Multi-frame sampling (4–32 frames), median/mean probability aggregation, anomaly variance tracking, verdict confidence, and sampled frame preview timeline.
- **📊 Benchmark & Metrics**: Confusion matrix, ROC-AUC, FPR, FNR, and threshold calibration tables.
- **📐 Architecture & Methodology**: Pipeline flow diagrams, dual-path inference math, and system design specifications.

#### 🖥️ Gradio Web Application

Launch the alternative Gradio interface:

```bash
# HF Spaces & local Gradio deployment
python app.py

# Or the legacy web app:
python web-app.py
```

#### 🔍 Command Line Classification

Classify individual images:

```bash
python classify.py path/to/your/image.jpg
```

#### 🎥 Video Analysis via CLI

Process videos from a folder:

```bash
# Place videos in 'videos_to_predict' folder, then run:
python inference/video_inference.py
```

---

## ☁️ Deployment to Streamlit Community Cloud (Free Tier)

This repository is optimized for deployment on [Streamlit Community Cloud](https://streamlit.io/cloud):

### 1. Push Repository to GitHub
Ensure all code, model checkpoints, and configuration are committed and pushed:
```bash
git add streamlit_app.py .streamlit/config.toml requirements.txt packages.txt README.md
git commit -m "Add Streamlit Cloud deployment support"
git push origin main
```

### 2. Connect to Streamlit Community Cloud
1. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
2. Click **New app**.
3. Configure the deployment settings:
   - **Repository**: `SonuSaw2005/DeepfakeDetector` (or your repository URL)
   - **Branch**: `main`
   - **Main file path**: `streamlit_app.py`
   - **App URL**: Choose a custom subdomain (e.g. `deepfake-detector-ai.streamlit.app`)
4. Click **Deploy!**

### 3. Cloud Configuration & Resource Notes
- **System Dependencies**: Streamlit Cloud automatically detects and installs packages listed in `packages.txt` (`ffmpeg`, `libsm6`, `libxext6`) via Debian `apt-get` for OpenCV and video codec support.
- **Python Dependencies**: Installed automatically from `requirements.txt`.
- **CPU & Memory Budget**: Streamlit Cloud's free tier provides 1 CPU core and ~1 GB RAM:
  - `@st.cache_resource` ensures the PyTorch model and YuNet ONNX face detector are loaded into memory exactly once.
  - Video analysis uses indexed frame seeking (`cap.set(cv2.CAP_PROP_POS_FRAMES)`) and downscaling to avoid memory spikes.
  - Recommended upload limit: images up to 15 MB, videos up to 100 MB.

## 📂 Supported Datasets

This deepfake detection system supports various popular deepfake datasets. Below are the recommended datasets for training and evaluation:

### 🎬 Video-based Datasets

#### **FaceForensics++**
- **Description**: One of the most comprehensive deepfake datasets with 4 manipulation methods
- **Size**: ~1,000 original videos, ~4,000 manipulated videos
- **Manipulations**: Deepfakes, Face2Face, FaceSwap, NeuralTextures
- **Quality**: Raw, c23 (light compression), c40 (heavy compression)
- **Download**: [GitHub Repository](https://github.com/ondyari/FaceForensics)
- **Usage**: Excellent for training robust models across different manipulation types

#### **Celeb-DF (v2)**
- **Description**: High-quality celebrity deepfake dataset
- **Size**: 590 real videos, 5,639 deepfake videos
- **Quality**: High-resolution with improved visual quality
- **Download**: [Official Website](https://github.com/yuezunli/celeb-deepfakeforensics)
- **Usage**: Great for testing model performance on high-quality deepfakes

#### **DFDC (Deepfake Detection Challenge)**
- **Description**: Facebook's large-scale deepfake detection dataset
- **Size**: ~100,000 videos (real and fake)
- **Diversity**: Multiple actors, ethnicities, and ages
- **Download**: [Kaggle Competition](https://www.kaggle.com/c/deepfake-detection-challenge)
- **Usage**: Large-scale training and benchmarking

#### **DFD (Google's Deepfake Detection Dataset)**
- **Description**: Google/Jigsaw deepfake dataset
- **Size**: ~3,000 deepfake videos
- **Quality**: High-quality with various compression levels
- **Download**: [FaceForensics++ repository](https://github.com/ondyari/FaceForensics)
- **Usage**: Additional training data for model robustness

### 🖼️ Image-based Datasets

#### **140k Real and Fake Faces**
- **Description**: Large collection of real and AI-generated face images
- **Size**: ~140,000 images
- **Source**: StyleGAN-generated faces vs real faces
- **Download**: [Kaggle Dataset](https://www.kaggle.com/xhlulu/140k-real-and-fake-faces)
- **Usage**: Perfect for image-based deepfake detection training

#### **CelebA-HQ**
- **Description**: High-quality celebrity face dataset
- **Size**: 30,000 high-resolution images
- **Quality**: 1024×1024 resolution
- **Download**: [GitHub Repository](https://github.com/tkarras/progressive_growing_of_gans)
- **Usage**: Real face examples for training

### 🔧 Dataset Preparation

#### Option 1: Download Pre-processed Datasets
1. Download your chosen dataset from the links above
2. Extract to the `data/` folder
3. Organize as shown in the training section below

#### Option 2: Use Dataset Preparation Tools
Use our built-in tools to prepare datasets. Edit the source/destination paths inside each script before running:

```bash
# Extract frames from videos (every 15th frame) and split into train/val
# Edit source & dest paths in the script, then run:
python tools/split_video_dataset.py

# Split an existing image dataset into 80/20 train/validation
# Edit source_dataset & destination paths in the script, then run:
python tools/split_train_val.py

# Extract frames from a single video directory
# Edit video_dir & output_dir in the script, then run:
python tools/split_dataset.py
```

### 📋 Dataset Recommendations

- **For Beginners**: Start with **140k Real and Fake Faces** (image-based, easy to work with)
- **For Research**: Use **FaceForensics++** (comprehensive, multiple manipulation types)
- **For Production**: Combine **DFDC** + **Celeb-DF** (large scale, diverse)
- **For High-Quality Testing**: Use **Celeb-DF v2** (challenging, high-quality deepfakes)

### ⚠️ Dataset Usage Notes

- **Ethical Use**: These datasets are for research purposes only
- **Legal Compliance**: Ensure compliance with dataset licenses and terms of use
- **Privacy**: Respect privacy rights of individuals in the datasets
- **Citation**: Properly cite the original dataset papers when publishing research

## 🏋️ Training

### Dataset Structure

Organize your training data in the `data` folder as follows:
```
data/
├── train/
│   ├── real/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   └── fake/
│       ├── fake1.jpg
│       └── fake2.jpg
└── validation/
    ├── real/
    └── fake/
```

### Configuration

Update `config.yaml` with your dataset paths:

```yaml
train_paths:
  - data/train

val_paths:
  - data/validation

lr: 0.0001
batch_size: 4
num_epochs: 10
```

### Start Training

```bash
python main_trainer.py
```

The training will:
- Use PyTorch Lightning for efficient training
- Save best model based on validation loss
- Log metrics to TensorBoard
- Apply early stopping to prevent overfitting

### Monitor Training

View training progress with TensorBoard:

```bash
tensorboard --logdir lightning_logs
```

## 📁 Project Structure

```
├── streamlit_app.py              # Modern Streamlit UI (Streamlit Cloud entry point)
├── app.py                        # Gradio deployment app (Hugging Face Spaces)
├── web-app.py                    # Original Gradio interface
├── packages.txt                  # Debian system dependencies (ffmpeg, libsm6, libxext6)
├── requirements.txt              # Python dependencies
├── .streamlit/
│   └── config.toml               # Streamlit theme and performance configuration
├── main_trainer.py               # Primary training script (PyTorch Lightning)
├── classify.py                   # CLI image classification utility
├── evaluate.py                   # Scientific benchmark & metric evaluation
├── realeval.py                   # Real-world evaluation & noise stress-testing
├── config.yaml                   # Model and dataset configuration
├── README.md                     # Project documentation
├── ARCHITECTURE.md               # System architecture & design
├── LICENSE                       # MIT License
├── .gitignore                    # Git ignore rules
├── models/
│   ├── best_model-v3.pt          # EfficientNet-B0 trained checkpoint (Dropout 0.4 + Linear 2)
│   └── face_detection_yunet.onnx # OpenCV YuNet deep-learning face detector
├── inference/
│   ├── model_utils.py            # Model architecture builder and checkpoint loader
│   ├── face_detector.py          # YuNet ONNX face detector with Haar fallback
│   ├── reliability_utils.py      # Dual-path TTA inference, threshold calibration, and margin
│   ├── video_utils.py            # Multi-frame video extraction & temporal aggregation
│   ├── video_inference.py        # Video inference CLI batch runner
│   └── export_onnx.py            # ONNX export utility
├── realworld_samples/            # Verified sample genuine & manipulated media
├── data/                         # Dataset storage (not tracked by git)
│   ├── train/                    # Training data
│   └── validation/               # Validation data
├── datasets/
│   └── hybrid_loader.py          # Custom dataset loader
├── lightning_modules/
│   └── detector.py               # PyTorch Lightning module
└── tools/                        # Dataset preparation utilities
    ├── export_to_pt.py           # .ckpt → .pt model converter
    ├── split_dataset.py          # Video frame extractor
    ├── split_train_val.py        # 80/20 train/val splitter
    └── split_video_dataset.py    # Video-aware dataset splitter
```

## 🛠️ Model Architecture

- **Backbone**: EfficientNet-B0 (pre-trained on ImageNet)
- **Classifier**: Custom 2-class classifier with dropout (0.4)
- **Input Size**: 224x224 RGB images
- **Output**: Binary classification (Real/Fake) with confidence scores

## 📊 Performance

- **Inference Speed**: Real-time on GPU, ~200ms per image on CPU
- **Input Support**: Images (.jpg, .png) and videos (.mp4, .mov)
- **Video Analysis**: 10-frame uniform sampling with probability averaging
- **Robustness**: Tested with Gaussian blur and JPEG compression noise simulation (`realeval.py`)

> **Note**: Accuracy metrics depend on your training dataset. Monitor `val_loss` and `val_acc` via TensorBoard during training.

## 🔧 Advanced Usage

### Export to ONNX

Convert PyTorch model to ONNX format:

```bash
python inference/export_onnx.py
```

### Batch Evaluation

Evaluate a folder of real-world samples with optional noise simulation:

```bash
# Place test images/videos in realworld_samples/ folder, then run:
python realeval.py
```

### Scientific Evaluation & Benchmark

Run a rigorous scientific evaluation computing Accuracy, Precision, Recall, F1, ROC-AUC, FPR, FNR, confusion matrix, and multi-mode comparison:

```bash
# Evaluate validation dataset comparing full_image, face_only, and combined modes:
python evaluate.py --dataset_dir data/validation --compare_modes
```


### Export Checkpoint to PyTorch

Convert a Lightning `.ckpt` to a standalone `.pt` file:

```bash
# Edit ckpt_path and pt_output in the script, then run:
python tools/export_to_pt.py
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 🙏 Acknowledgments

- EfficientNet architecture by Google Research
- PyTorch Lightning for training infrastructure
- Gradio for web interface framework
- The research community for deepfake detection advances

---

## 📄 License

This project is licensed under the **MIT License**.

---

⭐ **Star this repository if you found it helpful!**
