import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from inference.model_utils import load_detector_model
from inference.reliability_utils import predict_reliable, categorize_probability, STANDARD_PREPROCESS

# === Load model with verified training architecture ===
model = load_detector_model("models/best_model-v3.pt", device="cpu")

def distort(image: Image.Image, simulate: bool = True) -> Image.Image:
    """
    Applies optional perturbation (Gaussian blur and JPEG re-compression).
    """
    if not simulate:
        return image

    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    if np.random.rand() < 0.5:
        img_bgr = cv2.GaussianBlur(img_bgr, (5, 5), 0)

    if np.random.rand() < 0.5:
        _, enc = cv2.imencode('.jpg', img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 40])
        img_bgr = cv2.imdecode(enc, 1)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

def evaluate(folder="realworld_samples/", simulate_noise=True, threshold=0.50):
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
        print(f"[Folder Created] Created folder '{folder}'. Place test files in it and run again.")
        return

    files = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
    if not files:
        print(f"[Folder Empty] Folder '{folder}' is empty. Place test images/videos in it.")
        return

    print("\n" + "="*70)
    print(f"BATCH EVALUATION: folder='{folder}' | Noise Simulation: {simulate_noise}")
    print("="*70)

    for file in files:
        path = os.path.join(folder, file)
        try:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                image = Image.open(path).convert("RGB")
                test_img = distort(image, simulate=simulate_noise)
                probs, meta = predict_reliable(model, STANDARD_PREPROCESS, test_img, device="cpu", mode="combined")
                fake_prob = probs[1].item()
                info = categorize_probability(fake_prob, threshold=threshold)
                print(f"{file:<30} -> {info['emoji']} {info['verdict']:<15} (Real: {info['real_prob']*100:.1f}%, Fake: {info['fake_prob']*100:.1f}%) [Conf: {info['confidence']}]")
            elif file.lower().endswith((".mp4", ".mov", ".avi")):
                from inference.video_utils import analyze_video
                res = analyze_video(path, model, preprocess_fn=STANDARD_PREPROCESS, aggregation="median", threshold=threshold)
                if not res["success"]:
                    print(f"{file:<30} -> [Error] {res['error']}")
                else:
                    print(f"{file:<30} -> {res['emoji']} {res['verdict']:<15} (Real: {res['real_prob']*100:.1f}%, Fake: {res['fake_prob']*100:.1f}%) [Frames: {res['frames_analyzed']}]")
            else:
                print(f"{file:<30} -> [Unsupported Format]")
        except Exception as e:
            print(f"{file:<30} -> [Exception: {e}]")

    print("="*70 + "\n")

if __name__ == "__main__":
    evaluate(simulate_noise=True)
