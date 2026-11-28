import argparse
import os
import sys
import torch
from PIL import Image

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from inference.model_utils import load_detector_model
from inference.reliability_utils import predict_reliable, categorize_probability, STANDARD_PREPROCESS

def predict_image(image_path, model, mode="combined", threshold=0.50):
    if not os.path.exists(image_path):
        print(f"Error: File not found: {image_path}")
        return

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error opening image: {e}")
        return

    probs, meta = predict_reliable(model, STANDARD_PREPROCESS, image, device="cpu", mode=mode)

    if not meta["quality_ok"]:
        print("\n" + "="*55)
        print("[!] UNABLE TO DETERMINE RELIABLY")
        print(f"Reason: {meta['quality_message']}")
        print(f"Input Resolution: {meta['input_resolution']}")
        print("="*55)
        return

    fake_prob = probs[1].item()
    info = categorize_probability(fake_prob, threshold=threshold)

    print("\n" + "="*55)
    print(f"Prediction:          {info['emoji']} {info['verdict']}")
    print(f"Confidence Level:    {info['confidence']}")
    print(f"Real Probability:    {info['real_prob']*100:.2f}%")
    print(f"Deepfake Probability:{info['fake_prob']*100:.2f}%")
    print(f"Decision Threshold:  {info['threshold']:.2f}")
    print(f"Faces Detected:      {meta['faces_detected']}")
    print(f"Input Resolution:    {meta['input_resolution']}")
    print(f"Inference Mode:      {meta['mode_used']}")
    print(f"\nDetails:             {info['details']}")
    print(f"Note:                {info['disclaimer']}")
    print("="*55 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify image authenticity using EfficientNet-B0")
    parser.add_argument("image_path", help="Path to image file (.jpg/.png)")
    parser.add_argument("--mode", choices=["combined", "full_image", "face_only"], default="combined",
                        help="Inference mode: combined, full_image, or face_only")
    parser.add_argument("--threshold", type=float, default=0.50, help="Classification decision threshold (default: 0.50)")
    args = parser.parse_args()

    model = load_detector_model()
    predict_image(args.image_path, model, mode=args.mode, threshold=args.threshold)
