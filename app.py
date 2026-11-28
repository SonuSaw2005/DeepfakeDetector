import os
import sys
from pathlib import Path
import mimetypes
import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw
import gradio as gr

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
from inference.reliability_utils import (
    predict_reliable,
    categorize_probability,
    STANDARD_PREPROCESS
)
from inference.video_utils import analyze_video

# === Device & Model Initialization ===
device = "cuda" if torch.cuda.is_available() else "cpu"
model_checkpoint_path = BASE_DIR / "models" / "best_model-v3.pt"
model = load_detector_model(str(model_checkpoint_path), device=device)

# Safety constraints for cloud CPU execution
MAX_IMAGE_DIM = 1920
MAX_VIDEO_FILE_SIZE_MB = 100

def draw_boxes_on_image(pil_img: Image.Image, boxes: list):
    """
    Draws neat bounding boxes on detected faces for the visual preview.
    """
    if not boxes:
        return pil_img
    annotated = pil_img.copy()
    draw = ImageDraw.Draw(annotated)
    for (x1, y1, x2, y2) in boxes:
        for offset in range(3):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline="#22c55e")
    return annotated

def predict_media(file_obj, inference_mode="combined", threshold_val=0.50):
    if file_obj is None:
        return (
            "⚠️ No file selected",
            "N/A",
            "N/A",
            "None",
            "Please upload an image (.jpg, .png) or video (.mp4, .mov) to analyze.",
            None
        )

    # In Gradio, file_obj may be a filepath str or an object with .name
    path = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", None)
    if not path or not os.path.exists(path):
        return "❌ File error", "0%", "0%", "None", "The uploaded file could not be read.", None

    mime, _ = mimetypes.guess_type(path)

    # 1. Image Pipeline
    if (mime and mime.startswith("image")) or path.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            return "❌ Error loading image", "0%", "0%", "None", f"Failed to open image file: {e}", None

        orig_res = f"{img.width}x{img.height}"

        # Safe downscaling for giant photos to avoid CPU memory spikes
        if max(img.width, img.height) > MAX_IMAGE_DIM:
            img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)

        probs, meta = predict_reliable(
            model,
            STANDARD_PREPROCESS,
            img,
            device=device,
            mode=inference_mode
        )

        if not meta["quality_ok"]:
            return (
                "⚠️ Unable to Determine Reliably",
                "N/A",
                "N/A",
                "None",
                f"**Quality Check Failed**: {meta['quality_message']}\n"
                f"- Input Resolution: {orig_res}\n"
                "- Quality is insufficient for scientific deepfake analysis.",
                img
            )

        fake_prob = probs[1].item()
        info = categorize_probability(fake_prob, threshold=threshold_val)

        annotated_preview = draw_boxes_on_image(img, meta.get("face_boxes", []))

        analysis_md = (
            f"### 📋 Technical Diagnostics\n"
            f"- **Verdict**: {info['emoji']} **{info['verdict']}**\n"
            f"- **Confidence Assessment**: **{info['confidence']}**\n"
            f"- **Faces Detected**: {meta['faces_detected']}\n"
            f"- **Input Resolution**: {orig_res} (Processed at: {img.width}x{img.height})\n"
            f"- **Inference Pipeline**: EfficientNet-B0 (`best_model-v3.pt`)\n"
            f"- **Decision Threshold**: {info['threshold']:.2f} (Inconclusive margin: [{info['inconclusive_bounds'][0]*100:.0f}% - {info['inconclusive_bounds'][1]*100:.0f}%])\n"
            f"- **Inference Mode**: {meta['mode_used']}\n\n"
            f"**Details**: {info['details']}\n\n"
            f"⚠️ *{info['disclaimer']}*"
        )

        return (
            f"{info['emoji']} {info['verdict']}",
            f"{info['real_prob']*100:.2f}%",
            f"{info['fake_prob']*100:.2f}%",
            info['confidence'],
            analysis_md,
            annotated_preview
        )

    # 2. Video Pipeline
    elif (mime and mime.startswith("video")) or path.lower().endswith((".mp4", ".mov", ".avi", ".webm", ".mkv")):
        # File size check
        file_size_mb = os.path.getsize(path) / (1024 * 1024)
        if file_size_mb > MAX_VIDEO_FILE_SIZE_MB:
            return (
                "❌ Video Too Large",
                "0%",
                "0%",
                "None",
                f"Video file size ({file_size_mb:.1f}MB) exceeds the maximum allowed limit ({MAX_VIDEO_FILE_SIZE_MB}MB) for cloud CPU execution.",
                None
            )

        res = analyze_video(
            path,
            model,
            preprocess_fn=STANDARD_PREPROCESS,
            num_samples=16,
            aggregation="median",
            threshold=threshold_val,
            mode=inference_mode,
            device=device
        )

        if not res["success"]:
            return (
                "❌ Video Processing Error",
                "0%",
                "0%",
                "None",
                f"**Error**: {res['error']}",
                None
            )

        variance_note = "⚠️ High inter-frame variance detected (predictions differ significantly across frames)." if res["high_variance"] else "Stable across frames."

        analysis_md = (
            f"### 🎬 Video Analysis Diagnostics\n"
            f"- **Verdict**: {res['emoji']} **{res['verdict']}**\n"
            f"- **Confidence Assessment**: **{res['confidence']}**\n"
            f"- **Valid Frames Analyzed**: {res['frames_analyzed']} / {res['frames_sampled']} sampled (Total video frames: {res['total_video_frames']})\n"
            f"- **Aggregation Method**: Robust {res['aggregation_used'].capitalize()} (Mean={res['mean_fake_prob']*100:.1f}%, Median={res['median_fake_prob']*100:.1f}%, σ={res['std_dev']:.2f})\n"
            f"- **Inter-Frame Stability**: {variance_note}\n"
            f"- **Total Faces Observed**: {res['total_faces_found']}\n"
            f"- **Model**: EfficientNet-B0 (`best_model-v3.pt`)\n"
            f"- **Threshold Used**: {res['threshold']:.2f}\n\n"
            f"**Details**: {res['details']}\n\n"
            f"⚠️ *{res['disclaimer']}*"
        )

        return (
            f"{res['emoji']} {res['verdict']}",
            f"{res['real_prob']*100:.2f}%",
            f"{res['fake_prob']*100:.2f}%",
            res['confidence'],
            analysis_md,
            res['preview_frame']
        )

    else:
        return (
            "Unsupported file type",
            "N/A",
            "N/A",
            "None",
            "Please upload a supported image (.jpg, .jpeg, .png) or video (.mp4, .mov, .avi).",
            None
        )

# === Custom Responsive CSS ===
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&display=swap');

.gradio-container {
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: linear-gradient(135deg, #0b0f19 0%, #111827 50%, #1e1b4b 100%) !important;
    color: #f3f4f6 !important;
    max-width: 1100px !important;
    margin: 20px auto !important;
    padding: 24px !important;
    border-radius: 24px !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4) !important;
}

.header-container {
    text-align: center !important;
    margin-bottom: 24px !important;
}

.header-container h1 {
    font-size: 2.6rem !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #38bdf8 0%, #a855f7 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    margin-bottom: 6px !important;
    letter-spacing: -0.02em !important;
}

.header-container p {
    font-size: 1.05rem !important;
    color: #9ca3af !important;
    font-weight: 300 !important;
}

.badge-tag {
    display: inline-block;
    background: rgba(56, 189, 248, 0.15);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 4px 12px;
    border-radius: 12px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 12px;
}

.file-upload-box {
    border: 2px dashed rgba(168, 85, 247, 0.3) !important;
    background: rgba(17, 24, 39, 0.6) !important;
    border-radius: 16px !important;
}

.metric-card {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 12px !important;
    padding: 10px !important;
}

.verdict-box input {
    font-size: 1.35rem !important;
    font-weight: 800 !important;
    text-align: center !important;
}

.prob-box input {
    font-size: 1.25rem !important;
    font-weight: 700 !important;
    text-align: center !important;
}

.preview-box {
    border-radius: 16px !important;
    overflow: hidden !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
}

.footer-info {
    text-align: center;
    color: #6b7280;
    font-size: 0.85rem;
    margin-top: 30px;
    border-top: 1px solid rgba(255, 255, 255, 0.05);
    padding-top: 15px;
}
"""

# === Gradio Blocks UI ===
with gr.Blocks(title="Deepfake Detection System") as demo:
    gr.HTML(
        """
        <div class="header-container">
            <span class="badge-tag">🎓 Final-Year Capstone Project · Computer Vision & Deep Learning</span>
            <h1>🧠 Deepfake Detection & Media Reliability System</h1>
            <p>Multi-modal media authenticity analysis powered by EfficientNet-B0 and YuNet Deep Face Detection</p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=5):
            file_input = gr.File(
                label="Upload Image or Video",
                file_types=[".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".avi"],
                elem_classes="file-upload-box"
            )

            with gr.Accordion("⚙️ Advanced Detection Settings", open=False):
                inference_mode_dropdown = gr.Dropdown(
                    label="Inference Mode",
                    choices=["combined", "full_image", "face_only"],
                    value="combined",
                    info="Combined mode fuses deep face crop features (YuNet) with full scene context."
                )
                threshold_slider = gr.Slider(
                    label="Classification Decision Threshold",
                    minimum=0.10,
                    maximum=0.90,
                    value=0.50,
                    step=0.05,
                    info="Default: 0.50. Borderline results within ±0.08 are classified as Inconclusive."
                )

            with gr.Row():
                prediction_box = gr.Textbox(
                    label="Final Verdict",
                    interactive=False,
                    elem_classes=["metric-card", "verdict-box"]
                )
                confidence_box = gr.Textbox(
                    label="Confidence Level",
                    interactive=False,
                    elem_classes=["metric-card", "prob-box"]
                )

            with gr.Row():
                real_prob_box = gr.Textbox(
                    label="Real Probability",
                    interactive=False,
                    elem_classes=["metric-card", "prob-box"]
                )
                fake_prob_box = gr.Textbox(
                    label="Deepfake Probability",
                    interactive=False,
                    elem_classes=["metric-card", "prob-box"]
                )

            diagnostics_md = gr.Markdown(
                value="*Upload media or select an example below to view detailed statistical diagnostics.*"
            )

        with gr.Column(scale=4):
            preview_img = gr.Image(
                label="Visual Analysis & Detected Faces",
                interactive=False,
                elem_classes="preview-box"
            )

    # Pre-loaded examples for evaluator review
    example_samples = [
        [str(BASE_DIR / "realworld_samples" / "sample_genuine_1.jpg"), "combined", 0.50],
        [str(BASE_DIR / "realworld_samples" / "sample_genuine_2.jpg"), "combined", 0.50],
        [str(BASE_DIR / "realworld_samples" / "sample_manipulated_1.jpg"), "combined", 0.50],
        [str(BASE_DIR / "realworld_samples" / "sample_manipulated_2.jpg"), "combined", 0.50]
    ]
    # Filter only available examples
    valid_examples = [ex for ex in example_samples if os.path.exists(ex[0])]

    if valid_examples:
        gr.Examples(
            examples=valid_examples,
            inputs=[file_input, inference_mode_dropdown, threshold_slider],
            outputs=[prediction_box, real_prob_box, fake_prob_box, confidence_box, diagnostics_md, preview_img],
            fn=predict_media,
            cache_examples=False,
            label="🧪 Evaluation Test Samples (Click to analyze immediately)"
        )

    gr.HTML(
        """
        <div class="footer-info">
            <p><strong>System Architecture:</strong> PyTorch · EfficientNet-B0 · OpenCV YuNet ONNX · Gradio UI</p>
            <p><em>Notice: Model scores indicate statistical classifier probabilities. Final forensic decisions should combine algorithmic output with contextual verification.</em></p>
        </div>
        """
    )

    def on_change_handler(file_obj, mode, th):
        return predict_media(file_obj, inference_mode=mode, threshold_val=th)

    inputs_list = [file_input, inference_mode_dropdown, threshold_slider]
    outputs_list = [
        prediction_box,
        real_prob_box,
        fake_prob_box,
        confidence_box,
        diagnostics_md,
        preview_img
    ]

    file_input.change(fn=on_change_handler, inputs=inputs_list, outputs=outputs_list)
    inference_mode_dropdown.change(fn=on_change_handler, inputs=inputs_list, outputs=outputs_list)
    threshold_slider.change(fn=on_change_handler, inputs=inputs_list, outputs=outputs_list)

if __name__ == "__main__":
    demo.launch(share=True, css=custom_css)

