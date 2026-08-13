import gradio as gr
import torch
import mimetypes
from PIL import Image
import cv2
from torchvision.models import efficientnet_b0
from torchvision import transforms

# === Load Model ===
def load_model():
    model = efficientnet_b0()
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load("models/best_model-v3.pt", map_location="cpu"))
    model.eval()
    return model

model = load_model()

from inference.reliability_utils import predict_reliable, get_threat_zone

# === Preprocessing ===
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# === Inference Logic ===
def predict_file(file_obj):
    if file_obj is None:
        return "⚠️ No file selected", "", None

    path = file_obj.name
    mime, _ = mimetypes.guess_type(path)

    if mime and mime.startswith("image"):
        img = Image.open(path).convert("RGB")
        probs = predict_reliable(model, preprocess, img, device="cpu")
        fake_prob = probs[1].item()
        label, info, emoji = get_threat_zone(fake_prob)
        return f"{emoji} {label}", info, img

    elif mime and mime.startswith("video"):
        import numpy as np
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return "❌ Error reading video", "", None
        
        indexes = np.linspace(0, total - 1, num=10, dtype=int)
        frames = []
        for i in range(total):
            ret, frame = cap.read()
            if not ret:
                break
            if i in indexes:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))
        cap.release()

        if not frames:
            return "❌ No frames extracted", "", None

        all_probs = []
        for frame in frames:
            prob = predict_reliable(model, preprocess, frame, device="cpu")
            all_probs.append(prob)
        
        avg_prob = torch.mean(torch.stack(all_probs), dim=0)
        fake_prob = avg_prob[1].item()
        label, info, emoji = get_threat_zone(fake_prob)
        
        # Use the middle frame as preview
        preview_img = frames[len(frames) // 2]
        return f"{emoji} {label}", f"{info} (Avg over {len(frames)} frames)", preview_img

    else:
        return "Unsupported file type", "", None

# === Custom CSS ===
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

.gradio-container {
    font-family: 'Outfit', -apple-system, sans-serif !important;
    background: linear-gradient(135deg, #0b0f19 0%, #111827 50%, #1e1b4b 100%) !important;
    color: #f3f4f6 !important;
    max-width: 950px !important;
    margin: 40px auto !important;
    padding: 30px !important;
    border-radius: 24px !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4) !important;
    backdrop-filter: blur(10px) !important;
}

.header-container {
    text-align: center !important;
    margin-bottom: 30px !important;
}

.header-container h1 {
    font-size: 2.8rem !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #38bdf8 0%, #a855f7 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    margin-bottom: 8px !important;
    letter-spacing: -0.03em !important;
}

.header-container p {
    font-size: 1.1rem !important;
    color: #9ca3af !important;
    font-weight: 300 !important;
}

.file-upload-box {
    border: 2px dashed rgba(168, 85, 247, 0.3) !important;
    background: rgba(17, 24, 39, 0.6) !important;
    border-radius: 16px !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
}

.file-upload-box:hover {
    border-color: #a855f7 !important;
    box-shadow: 0 0 15px rgba(168, 85, 247, 0.15) !important;
    transform: translateY(-2px) !important;
}

.result-card {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    border-radius: 12px !important;
    padding: 12px !important;
    transition: all 0.3s ease !important;
}

.result-card:hover {
    border-color: rgba(255, 255, 255, 0.1) !important;
    background: rgba(255, 255, 255, 0.05) !important;
}

.prediction-box input {
    font-size: 1.3rem !important;
    font-weight: 800 !important;
    text-align: center !important;
    letter-spacing: 0.05em !important;
}

.confidence-box input {
    font-size: 1.3rem !important;
    font-weight: 700 !important;
    text-align: center !important;
    color: #38bdf8 !important;
}

.preview-box {
    border-radius: 16px !important;
    overflow: hidden !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.2) !important;
}
"""

# === Gradio UI ===
with gr.Blocks(title="Deepfake Detector", css=custom_css) as demo:
    gr.HTML(
        """
        <div class="header-container">
            <h1>🧠 Deepfake Detector</h1>
            <p>Analyze the authenticity of image and video media using high-performance AI models</p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=5):
            file_input = gr.File(
                label="Upload Image or Video",
                file_types=[".jpg", ".jpeg", ".png", ".mp4", ".mov"],
                elem_classes="file-upload-box"
            )
            
            with gr.Row():
                prediction = gr.Textbox(
                    label="Prediction",
                    interactive=False,
                    elem_classes=["result-card", "prediction-box"]
                )
                confidence = gr.Textbox(
                    label="Confidence / Score Info",
                    interactive=False,
                    elem_classes=["result-card", "confidence-box"]
                )

        with gr.Column(scale=4):
            preview = gr.Image(
                label="Preview / Analyzed Frame",
                interactive=False,
                elem_classes="preview-box"
            )

    def handle_input(file_obj):
        return predict_file(file_obj)

    file_input.change(
        fn=handle_input,
        inputs=file_input,
        outputs=[prediction, confidence, preview]
    )

demo.launch()
