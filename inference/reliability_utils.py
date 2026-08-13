import os
import cv2
import torch
import numpy as np
from PIL import Image

# Initialize Haar Cascade Face Detector safely
face_cascade = None
try:
    if hasattr(cv2, 'CascadeClassifier'):
        cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        face_cascade = cv2.CascadeClassifier(cascade_path)
except Exception as e:
    print(f"[Reliability Tool] Failed to load Haar Cascade face detector: {e}")

def extract_face(image: Image.Image, padding: float = 0.3) -> Image.Image:
    """
    Detects the largest face in a PIL image and crops it with optional padding.
    Falls back to returning None if no face is detected or detector is unavailable.
    """
    if face_cascade is None:
        return None
    try:
        # Convert PIL to CV2 grayscale image
        img_np = np.array(image)
        if len(img_np.shape) == 2:
            gray = img_np
        else:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            return None
            
        # Select largest face by area
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest_face
        
        # Calculate padding
        img_h, img_w = img_np.shape[:2]
        pad_w = int(w * padding)
        pad_h = int(h * padding)
        
        # Crop coordinates with boundaries check
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(img_w, x + w + pad_w)
        y2 = min(img_h, y + h + pad_h)
        
        cropped_np = img_np[y1:y2, x1:x2]
        return Image.fromarray(cropped_np)
    except Exception as e:
        # Gracefully handle any issues with OpenCV or format mismatch
        print(f"[Reliability Tool] Face detection skipped: {e}")
        return None

def get_threat_zone(fake_prob: float):
    """
    Maps fake probability to threat score zones as defined in ARCHITECTURE.md Section 12.
    Returns (label_text, details_text, emoji_char)
    """
    if fake_prob < 0.30:
        return "Real (Safe)", f"{(1 - fake_prob)*100:.2f}% (Safe - Low Risk)", "🟢"
    elif fake_prob < 0.50:
        return "Likely Real (Caution)", f"{(1 - fake_prob)*100:.2f}% (Caution - Low-Moderate Risk)", "🟡"
    elif fake_prob < 0.70:
        return "Suspicious (Warning)", f"{fake_prob*100:.2f}% (Warning - Moderate Risk)", "🟠"
    elif fake_prob < 0.90:
        return "Likely Deepfake (Danger)", f"{fake_prob*100:.2f}% (Danger - High Risk)", "🔴"
    else:
        return "Deepfake (Critical)", f"{fake_prob*100:.2f}% (Critical Risk - Manipulation Confirmed)", "🔴⚠️"

def predict_reliable(model, preprocess_fn, image: Image.Image, device="cpu"):
    """
    High-reliability prediction using:
    - Test-Time Augmentation (Original & Horizontal Flip)
    - Face Detection Cropping (when face is present and supported)
    - Weighted Ensemble of Face Crop (60%) and Full Image (40%)
    - Safe exception handling with standard prediction fallback
    """
    try:
        # Define TTA prediction on a single tensor
        def predict_tta(tensor):
            flipped_tensor = torch.flip(tensor, dims=[3])
            out_orig = model(tensor)
            out_flip = model(flipped_tensor)
            
            probs_orig = torch.softmax(out_orig, dim=1)
            probs_flip = torch.softmax(out_flip, dim=1)
            return (probs_orig + probs_flip) / 2.0

        # Predict full image
        full_tensor = preprocess_fn(image).unsqueeze(0).to(device)
        with torch.no_grad():
            full_prob = predict_tta(full_tensor)[0]  # Shape: [2]
            
        # Try face extraction
        face_img = extract_face(image)
        if face_img is not None:
            face_tensor = preprocess_fn(face_img).unsqueeze(0).to(device)
            with torch.no_grad():
                face_prob = predict_tta(face_tensor)[0]  # Shape: [2]
            
            # Combine probabilities
            combined_prob = 0.6 * face_prob + 0.4 * full_prob
        else:
            combined_prob = full_prob
            
        return combined_prob.cpu()
    except Exception as e:
        # Ultimate fallback to ensure the application never crashes
        print(f"[Reliability Tool] TTA/Face prediction failed: {e}. Falling back to standard inference.")
        try:
            tensor = preprocess_fn(image).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(tensor)
                prob = torch.softmax(out, dim=1)[0]
            return prob.cpu()
        except Exception as fallback_err:
            print(f"[Reliability Tool] Critical fallback failed: {fallback_err}")
            # Return neutral prediction if all fails
            return torch.tensor([0.5, 0.5])
