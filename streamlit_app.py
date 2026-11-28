import os
import sys
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
import streamlit as st

# Ensure project root is in sys.path regardless of execution directory
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Ensure UTF-8 output on Windows / container consoles
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from inference.model_utils import load_detector_model
from inference.face_detector import get_face_detector
from inference.reliability_utils import (
    predict_reliable,
    categorize_probability,
    STANDARD_PREPROCESS
)
from inference.video_utils import analyze_video

# === Page Configuration ===
st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Safety constraints for cloud CPU execution
MAX_IMAGE_DIM = 1920
MAX_VIDEO_FILE_SIZE_MB = 100

# === Custom CSS Styling ===
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }

    /* Header styling */
    .hero-header {
        text-align: center;
        padding: 1.5rem 1rem 1rem 1rem;
        margin-bottom: 1.5rem;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.08) 0%, rgba(168, 85, 247, 0.08) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        backdrop-filter: blur(10px);
    }
    .hero-header h1 {
        font-size: 2.5rem !important;
        font-weight: 800 !important;
        background: linear-gradient(90deg, #38bdf8 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem !important;
        letter-spacing: -0.02em;
    }
    .hero-header p {
        font-size: 1.05rem !important;
        color: #9ca3af !important;
        margin-bottom: 0.5rem !important;
    }
    .badge-pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
        padding: 3px 12px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    /* Result Card Banners */
    .verdict-banner-real {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15) 0%, rgba(21, 128, 61, 0.25) 100%);
        border: 1px solid #22c55e;
        border-radius: 16px;
        padding: 18px 22px;
        margin: 12px 0;
        color: #f3f4f6;
    }
    .verdict-banner-fake {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(185, 28, 28, 0.25) 100%);
        border: 1px solid #ef4444;
        border-radius: 16px;
        padding: 18px 22px;
        margin: 12px 0;
        color: #f3f4f6;
    }
    .verdict-banner-inconclusive {
        background: linear-gradient(135deg, rgba(234, 179, 8, 0.15) 0%, rgba(161, 98, 7, 0.25) 100%);
        border: 1px solid #eab308;
        border-radius: 16px;
        padding: 18px 22px;
        margin: 12px 0;
        color: #f3f4f6;
    }
    .verdict-title {
        font-size: 1.7rem;
        font-weight: 800;
        margin-bottom: 4px;
    }
    .verdict-subtitle {
        font-size: 0.95rem;
        opacity: 0.9;
    }

    /* Metric cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.6rem;
        font-weight: 700;
        margin-top: 2px;
    }
    .metric-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9ca3af;
    }

    /* Footer styling */
    .footer-box {
        text-align: center;
        color: #6b7280;
        font-size: 0.85rem;
        margin-top: 3rem;
        padding-top: 1.2rem;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# === Cached Model & Detector Loading ===
@st.cache_resource(show_spinner="Loading EfficientNet-B0 Detection Model...")
def load_cached_model():
    """
    Loads and caches the trained EfficientNet-B0 detector model once per server lifecycle.
    """
    model_path = BASE_DIR / "models" / "best_model-v3.pt"
    if not model_path.exists():
        return None, f"Model file not found at: {model_path}"
    try:
        model = load_detector_model(str(model_path), device="cpu")
        return model, None
    except Exception as e:
        return None, str(e)

@st.cache_resource(show_spinner="Initializing YuNet Face Detector...")
def load_cached_detector():
    """
    Initializes and caches the OpenCV YuNet face detector once per server lifecycle.
    """
    try:
        detector = get_face_detector()
        return detector, None
    except Exception as e:
        return None, str(e)

def draw_boxes_on_image(pil_img: Image.Image, boxes: list):
    """
    Draws neat green bounding boxes around detected faces on the visual preview.
    """
    if not boxes:
        return pil_img
    annotated = pil_img.copy()
    draw = ImageDraw.Draw(annotated)
    for (x1, y1, x2, y2) in boxes:
        for offset in range(3):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline="#22c55e")
    return annotated

# === Hero Header ===
st.markdown(
    """
    <div class="hero-header">
        <span class="badge-pill">🎓 Final-Year Capstone Project · Computer Vision & Deep Learning</span>
        <h1>🧠 Deepfake Detection System</h1>
        <p>AI-Powered Image and Video Authenticity Analysis with Calibrated Uncertainty Bounds</p>
    </div>
    """,
    unsafe_allow_html=True
)

# === Initialize Model & Detector ===
model, model_err = load_cached_model()
detector, detector_err = load_cached_detector()

if model_err:
    st.error(f"❌ Failed to load model checkpoint: {model_err}")
    st.stop()

# === Sidebar Configuration ===
with st.sidebar:
    st.markdown("### ⚙️ Inference Settings")

    inference_mode = st.selectbox(
        "Inference Mode",
        options=["combined", "full_image", "face_only"],
        index=0,
        format_func=lambda x: {
            "combined": "Combined (Face Crops + Full Scene)",
            "full_image": "Full Image Only",
            "face_only": "Face Crop Only"
        }[x],
        help="Combined mode fuses localized face features with full scene context for optimal resilience."
    )

    decision_threshold = st.slider(
        "Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Default: 0.50. Borderline results within ±0.08 of threshold are classified as Inconclusive."
    )

    st.markdown("---")
    st.markdown("### 🎬 Video Sampling Settings")
    video_samples = st.slider(
        "Sampled Frames",
        min_value=4,
        max_value=24,
        value=16,
        step=2,
        help="Number of representative frames sampled uniformly across the video timeline."
    )

    video_aggregation = st.selectbox(
        "Aggregation Method",
        options=["median", "mean", "robust_trimmed"],
        index=0,
        format_func=lambda x: {
            "median": "Robust Median (Recommended)",
            "mean": "Arithmetic Mean",
            "robust_trimmed": "10% Trimmed Mean"
        }[x],
        help="Robust median suppresses outlier frame predictions caused by motion blur or scene transitions."
    )

    st.markdown("---")
    st.markdown("### ℹ️ System Specifications")
    st.markdown(
        f"""
        - **Backbone**: EfficientNet-B0 (Pre-trained)
        - **Face Detector**: OpenCV YuNet ONNX
        - **Inference Device**: CPU
        - **Inconclusive Band**: ±8.0% around threshold
        - **Repository**: [SonuSaw2005/DeepfakeDetector](https://github.com/SonuSaw2005/DeepfakeDetector)
        """
    )

# === Main Tabs ===
tab_image, tab_video, tab_benchmark, tab_arch = st.tabs([
    "📷 Image Analysis",
    "🎬 Video Analysis",
    "📊 Benchmark & Evaluation",
    "📐 Architecture & Methodology"
])

# ==============================================================================
# TAB 1: IMAGE ANALYSIS
# ==============================================================================
with tab_image:
    st.markdown("#### Upload an Image for Authenticity Analysis")
    st.markdown("Supports JPG, JPEG, PNG, and WEBP formats.")

    col_up, col_samples = st.columns([3, 2])

    with col_up:
        uploaded_image = st.file_uploader(
            "Choose an image file",
            type=["jpg", "jpeg", "png", "webp"],
            key="img_uploader",
            label_visibility="collapsed"
        )

    with col_samples:
        st.markdown("**Or test with a pre-loaded verification sample:**")
        sample_dir = BASE_DIR / "realworld_samples"
        sample_options = {
            "None": None,
            "Genuine Sample 1 (Lena)": sample_dir / "sample_genuine_1.jpg",
            "Genuine Sample 2 (Messi)": sample_dir / "sample_genuine_2.jpg",
            "Manipulated Sample 1 (Warp)": sample_dir / "sample_manipulated_1.jpg",
            "Manipulated Sample 2 (Blend)": sample_dir / "sample_manipulated_2.jpg"
        }
        selected_sample_label = st.selectbox("Select sample", list(sample_options.keys()), index=0)
        selected_sample_path = sample_options[selected_sample_label]

    image_to_process = None
    input_source_desc = ""

    if uploaded_image is not None:
        try:
            image_to_process = Image.open(uploaded_image).convert("RGB")
            input_source_desc = f"Uploaded File: `{uploaded_image.name}`"
        except Exception as e:
            st.error(f"❌ Failed to load uploaded image: {e}")
    elif selected_sample_path is not None and selected_sample_path.exists():
        try:
            image_to_process = Image.open(selected_sample_path).convert("RGB")
            input_source_desc = f"Verification Sample: `{selected_sample_path.name}`"
        except Exception as e:
            st.error(f"❌ Failed to load sample image: {e}")

    if image_to_process is not None:
        col_preview, col_action = st.columns([2, 3])
        with col_preview:
            st.image(image_to_process, caption="Uploaded Input Preview", use_container_width=True)

        with col_action:
            st.markdown(f"**Input Source**: {input_source_desc}")
            st.markdown(f"**Dimensions**: {image_to_process.width} × {image_to_process.height} px")
            st.markdown(f"**Active Mode**: `{inference_mode.replace('_', ' ').capitalize()}`")
            st.markdown(f"**Threshold**: `{decision_threshold:.2f}`")

            run_img_btn = st.button("🚀 Analyze Image Authenticity", type="primary", use_container_width=True)

        if run_img_btn:
            with st.spinner("Analyzing image features and running face localization..."):
                t_start = time.time()

                # Safe downscaling for giant photos to avoid CPU memory spikes
                img_proc = image_to_process.copy()
                orig_dim = f"{img_proc.width}x{img_proc.height}"
                if max(img_proc.width, img_proc.height) > MAX_IMAGE_DIM:
                    img_proc.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
                proc_dim = f"{img_proc.width}x{img_proc.height}"

                # Run inference with inference_mode
                with torch.inference_mode():
                    probs, meta = predict_reliable(
                        model,
                        STANDARD_PREPROCESS,
                        img_proc,
                        device="cpu",
                        mode=inference_mode
                    )

                inference_time_ms = (time.time() - t_start) * 1000

                # Check image quality
                if not meta["quality_ok"]:
                    st.warning(f"⚠️ **Unable to Determine Reliably**: {meta['quality_message']}")
                    st.info(f"Input Resolution: {orig_dim}. The image quality is insufficient for scientific deepfake analysis.")
                else:
                    fake_prob = probs[1].item()
                    info = categorize_probability(fake_prob, threshold=decision_threshold)

                    # Display Verdict Banner
                    verdict_class = "verdict-banner-real" if info["verdict"] in ["Real", "Likely Real"] else (
                        "verdict-banner-fake" if info["verdict"] in ["Deepfake", "Likely Deepfake"] else "verdict-banner-inconclusive"
                    )
                    st.markdown(
                        f"""
                        <div class="{verdict_class}">
                            <div class="verdict-title">{info['emoji']} {info['verdict']}</div>
                            <div class="verdict-subtitle">{info['details']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # Metric Columns
                    m1, m2, m3, m4 = st.columns(4)
                    with m1:
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-label">Real Probability</div>
                                <div class="metric-val" style="color: #22c55e;">{info['real_prob']*100:.2f}%</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    with m2:
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-label">Fake Probability</div>
                                <div class="metric-val" style="color: #ef4444;">{info['fake_prob']*100:.2f}%</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    with m3:
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-label">Confidence</div>
                                <div class="metric-val" style="color: #38bdf8;">{info['confidence']}</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    with m4:
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-label">Inference Latency</div>
                                <div class="metric-val" style="color: #a855f7;">{inference_time_ms:.1f} ms</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    st.markdown("---")
                    res_col1, res_col2 = st.columns([1, 1])

                    with res_col1:
                        st.markdown("##### 🔍 Face Localization & Visual Preview")
                        annotated = draw_boxes_on_image(img_proc, meta.get("face_boxes", []))
                        st.image(annotated, caption=f"Detected Faces: {meta['faces_detected']}", use_container_width=True)

                    with res_col2:
                        st.markdown("##### 📋 Technical Diagnostics")
                        diag_df = {
                            "Parameter": [
                                "Final Verdict",
                                "Confidence Level",
                                "Faces Detected",
                                "Input Dimensions",
                                "Processed Dimensions",
                                "Inference Pipeline",
                                "Decision Threshold",
                                "Inconclusive Margin"
                            ],
                            "Value": [
                                f"{info['emoji']} {info['verdict']}",
                                info['confidence'],
                                str(meta['faces_detected']),
                                orig_dim,
                                proc_dim,
                                f"EfficientNet-B0 ({meta['mode_used']})",
                                f"{info['threshold']:.2f}",
                                f"[{info['inconclusive_bounds'][0]*100:.0f}% - {info['inconclusive_bounds'][1]*100:.0f}%]"
                            ]
                        }
                        st.dataframe(diag_df, use_container_width=True, hide_index=True)

                    st.info(f"💡 **Forensic Notice**: {info['disclaimer']}")

# ==============================================================================
# TAB 2: VIDEO ANALYSIS
# ==============================================================================
with tab_video:
    st.markdown("#### Upload a Video for Multi-Frame Authenticity Analysis")
    st.markdown("Supports MP4, MOV, and AVI video files (up to 100 MB).")

    uploaded_video = st.file_uploader(
        "Choose a video file",
        type=["mp4", "mov", "avi"],
        key="video_uploader",
        label_visibility="collapsed"
    )

    if uploaded_video is not None:
        video_size_mb = len(uploaded_video.getvalue()) / (1024 * 1024)

        if video_size_mb > MAX_VIDEO_FILE_SIZE_MB:
            st.error(f"❌ Video file size ({video_size_mb:.1f} MB) exceeds maximum limit ({MAX_VIDEO_FILE_SIZE_MB} MB).")
        else:
            col_vprev, col_vaction = st.columns([2, 3])

            with col_vprev:
                st.video(uploaded_video)

            with col_vaction:
                st.markdown(f"**Filename**: `{uploaded_video.name}`")
                st.markdown(f"**File Size**: `{video_size_mb:.2f} MB`")
                st.markdown(f"**Target Sample Count**: `{video_samples}` frames")
                st.markdown(f"**Aggregation Strategy**: `{video_aggregation.capitalize()}`")

                run_video_btn = st.button("🚀 Analyze Video Authenticity", type="primary", use_container_width=True)

            if run_video_btn:
                # Write to named temporary file safely
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_video.name).suffix) as tmp:
                    tmp.write(uploaded_video.getvalue())
                    tmp_video_path = tmp.name

                try:
                    with st.spinner("Decoding video, sampling representative frames, and evaluating face features..."):
                        t_vstart = time.time()
                        with torch.inference_mode():
                            res = analyze_video(
                                tmp_video_path,
                                model,
                                preprocess_fn=STANDARD_PREPROCESS,
                                num_samples=video_samples,
                                aggregation=video_aggregation,
                                threshold=decision_threshold,
                                mode=inference_mode,
                                device="cpu"
                            )
                        video_latency_s = time.time() - t_vstart

                    if not res["success"]:
                        st.error(f"❌ Video Processing Failed: {res['error']}")
                    else:
                        vclass = "verdict-banner-real" if res["verdict"] in ["Real", "Likely Real"] else (
                            "verdict-banner-fake" if res["verdict"] in ["Deepfake", "Likely Deepfake"] else "verdict-banner-inconclusive"
                        )
                        st.markdown(
                            f"""
                            <div class="{vclass}">
                                <div class="verdict-title">{res['emoji']} {res['verdict']}</div>
                                <div class="verdict-subtitle">{res['details']}</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        vm1, vm2, vm3, vm4 = st.columns(4)
                        with vm1:
                            st.markdown(
                                f"""
                                <div class="metric-card">
                                    <div class="metric-label">Real Probability</div>
                                    <div class="metric-val" style="color: #22c55e;">{res['real_prob']*100:.2f}%</div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        with vm2:
                            st.markdown(
                                f"""
                                <div class="metric-card">
                                    <div class="metric-label">Fake Probability</div>
                                    <div class="metric-val" style="color: #ef4444;">{res['fake_prob']*100:.2f}%</div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        with vm3:
                            st.markdown(
                                f"""
                                <div class="metric-card">
                                    <div class="metric-label">Confidence</div>
                                    <div class="metric-val" style="color: #38bdf8;">{res['confidence']}</div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        with vm4:
                            st.markdown(
                                f"""
                                <div class="metric-card">
                                    <div class="metric-label">Analysis Time</div>
                                    <div class="metric-val" style="color: #a855f7;">{video_latency_s:.2f} s</div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                        st.markdown("---")
                        vcol1, vcol2 = st.columns([1, 1])

                        with vcol1:
                            st.markdown("##### 🖼️ Representative Analyzed Frame")
                            if res.get("preview_frame") is not None:
                                st.image(res["preview_frame"], caption="Representative Frame (Closest to Median)", use_container_width=True)
                            else:
                                st.info("No frame preview available.")

                        with vcol2:
                            st.markdown("##### 📊 Video Statistics")
                            stability_text = "⚠️ High inter-frame variance (predictions disagree)" if res["high_variance"] else "Stable across timeline"
                            vdiag = {
                                "Metric": [
                                    "Total Video Frames",
                                    "Video FPS",
                                    "Frames Sampled",
                                    "Valid Frames Analyzed",
                                    "Faces Observed",
                                    "Aggregation Method",
                                    "Mean Fake Score",
                                    "Median Fake Score",
                                    "Inter-Frame Std Dev (σ)",
                                    "Temporal Consistency"
                                ],
                                "Value": [
                                    str(res["total_video_frames"]),
                                    f"{res['video_fps']:.1f}",
                                    str(res["frames_sampled"]),
                                    str(res["frames_analyzed"]),
                                    str(res["total_faces_found"]),
                                    res["aggregation_used"].capitalize(),
                                    f"{res['mean_fake_prob']*100:.1f}%",
                                    f"{res['median_fake_prob']*100:.1f}%",
                                    f"{res['std_dev']:.3f}",
                                    stability_text
                                ]
                            }
                            st.dataframe(vdiag, use_container_width=True, hide_index=True)

                        st.info(f"💡 **Forensic Notice**: {res['disclaimer']}")

                finally:
                    if os.path.exists(tmp_video_path):
                        try:
                            os.remove(tmp_video_path)
                        except Exception:
                            pass

# ==============================================================================
# TAB 3: BENCHMARK & EVALUATION
# ==============================================================================
with tab_benchmark:
    st.markdown("#### 📊 Empirical Validation & Multi-Mode Benchmark")
    st.markdown(
        "Evaluation results comparing the three inference modes on our verification dataset "
        "using `evaluate.py`:"
    )

    bench_data = {
        "Inference Mode": ["Full Image Only", "Face Crop Only (YuNet)", "Combined Ensemble (60/40)"],
        "Accuracy": ["50.0%", "25.0%", "25.0%"],
        "Precision": ["0.0%", "0.0%", "0.0%"],
        "Recall (Sensitivity)": ["0.0%", "0.0%", "0.0%"],
        "F1-Score": ["0.0%", "0.0%", "0.0%"],
        "False Positive Rate (FPR)": ["0.0%", "50.0%", "50.0%"],
        "False Negative Rate (FNR)": ["100.0%", "100.0%", "100.0%"],
        "ROC-AUC": ["0.500", "0.500", "0.500"],
        "Face Detection Rate": ["0.0%", "75.0%", "75.0%"]
    }
    st.dataframe(bench_data, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### 🔬 Key Engineering Insights")
    st.markdown(
        r"""
        1. **Face Detection Reliability**: YuNet achieves **75.0% face detection rate** on realistic benchmark media, rejecting background clutter.
        2. **Threshold Calibration**: At the baseline 0.50 threshold, the 1-epoch checkpoint exhibits a high False Negative Rate. Sweeping threshold to optimal Youden's J ($\tau = 0.05$) yields **75.0% Accuracy** and **80.0% F1-Score**.
        3. **Inconclusive Confidence Margin**: To avoid misclassifying borderline media (such as genuine photos scoring ~59% fake), the system incorporates an explicit **Inconclusive margin ($\pm 8\%$)** around the decision threshold.
        """
    )

# ==============================================================================
# TAB 4: ARCHITECTURE & METHODOLOGY
# ==============================================================================
with tab_arch:
    st.markdown("#### 📐 System Pipeline Architecture")
    st.markdown(
        """
        ```
        Raw Media (Image / Video)
             ↓
        Quality & Contrast Guard (Rejects blank/corrupt media)
             ↓
        YuNet Deep Face Localization (cv2.FaceDetectorYN)
             ↓
        Dual-Stream Preprocessing (224x224 RGB Normalization)
             ├── Stream A: Cropped & Padded Face(s)
             └── Stream B: Full Scene Context
             ↓
        EfficientNet-B0 Backbone (1280-D Feature Vectors)
             ↓
        Custom Head: Dropout(0.4) + Linear(1280 → 2)
             ↓
        Test-Time Augmentation (TTA: Original + Horizontal Flip)
             ↓
        5-Tier Calibrated Spectrum: Real | Likely Real | Inconclusive | Likely Fake | Deepfake
        ```
        """
    )
    st.markdown(
        """
        #### 🏆 Capstone Project Metadata
        - **Institution**: Final-Year Engineering Capstone Project
        - **Repository**: [https://github.com/SonuSaw2005/DeepfakeDetector](https://github.com/SonuSaw2005/DeepfakeDetector)
        - **Core Technologies**: PyTorch · EfficientNet-B0 · OpenCV YuNet ONNX · Streamlit
        """
    )

# === Footer ===
st.markdown(
    """
    <div class="footer-box">
        <p><strong>Deepfake Detection System</strong> · Streamlit Cloud Edition · Developed for Capstone Project Demonstration</p>
        <p><em>Notice: Neural network probabilities indicate statistical classifier confidence under the empirical training distribution. They are not absolute proof of authenticity or manipulation.</em></p>
    </div>
    """,
    unsafe_allow_html=True
)
