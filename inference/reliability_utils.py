import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from inference.face_detector import get_face_detector
from inference.model_utils import load_detector_model

# === Standard Transforms (Identical to Training) ===
# In main_trainer.py: Resize((224, 224)), ToTensor(), Normalize(...)
STANDARD_PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def letterbox_image(image: Image.Image, target_size=(224, 224), fill_color=(128, 128, 128)) -> Image.Image:
    """
    Optional aspect-preserving resize with neutral padding.
    """
    iw, ih = image.size
    tw, th = target_size
    scale = min(tw / iw, th / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    image_resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
    new_image = Image.new("RGB", target_size, fill_color)
    new_image.paste(image_resized, ((tw - nw) // 2, (th - nh) // 2))
    return new_image

LETTERBOX_PREPROCESS = transforms.Compose([
    transforms.Lambda(lambda img: letterbox_image(img, (224, 224))),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def check_image_quality(image: Image.Image):
    """
    Validates input image quality.
    Returns (is_valid: bool, reason: str)
    """
    w, h = image.size
    if w < 48 or h < 48:
        return False, f"Input resolution too small ({w}x{h}). Minimum supported size is 48x48."
    arr = np.array(image)
    if arr.std() < 3.0:
        return False, "Input image has near-zero contrast or is completely blank/solid."
    return True, "OK"

def categorize_probability(fake_prob: float, threshold: float = 0.50, inconclusive_margin: float = 0.08):
    """
    Maps probability to a 5-tier confidence classification with an explicit Inconclusive state.
    Returns a dict with classification metadata.
    """
    lower_bound = max(0.0, threshold - inconclusive_margin)
    upper_bound = min(1.0, threshold + inconclusive_margin)

    real_prob = 1.0 - fake_prob

    if lower_bound <= fake_prob <= upper_bound:
        verdict = "Inconclusive"
        confidence = "Low"
        emoji = "🟡"
        details = (f"Borderline score ({fake_prob*100:.2f}% Fake). "
                   f"Result falls in the uncertain range [{lower_bound*100:.0f}% - {upper_bound*100:.0f}%].")
    elif fake_prob > upper_bound:
        if fake_prob >= 0.75:
            verdict = "Deepfake"
            confidence = "High"
            emoji = "🔴"
            details = f"Strong evidence of manipulation ({fake_prob*100:.2f}% Fake)."
        else:
            verdict = "Likely Deepfake"
            confidence = "Medium"
            emoji = "🟠"
            details = f"Moderate indicators of manipulation ({fake_prob*100:.2f}% Fake)."
    else:
        if fake_prob <= 0.25:
            verdict = "Real"
            confidence = "High"
            emoji = "🟢"
            details = f"Strong indicators of authenticity ({real_prob*100:.2f}% Real)."
        else:
            verdict = "Likely Real"
            confidence = "Medium"
            emoji = "🟢"
            details = f"Moderate indicators of authenticity ({real_prob*100:.2f}% Real)."

    disclaimer = ("Model score indicates statistical classifier confidence; "
                  "it is not absolute proof of authenticity or manipulation.")

    return {
        "verdict": verdict,
        "confidence": confidence,
        "emoji": emoji,
        "details": details,
        "disclaimer": disclaimer,
        "real_prob": real_prob,
        "fake_prob": fake_prob,
        "threshold": threshold,
        "inconclusive_bounds": (lower_bound, upper_bound)
    }

def get_threat_zone(fake_prob: float, threshold: float = 0.50, inconclusive_margin: float = 0.08):
    """
    Backward-compatible wrapper for get_threat_zone returning (label, info, emoji).
    """
    info = categorize_probability(fake_prob, threshold, inconclusive_margin)
    label = f"{info['verdict']} ({info['confidence']} Confidence)"
    details = f"{info['details']} — Real: {info['real_prob']*100:.1f}%, Fake: {info['fake_prob']*100:.1f}%"
    return label, details, info['emoji']

def predict_single_tensor(model, tensor: torch.Tensor, use_tta: bool = True):
    """
    Runs model forward pass with optional Test-Time Augmentation (TTA: original + horizontal flip).
    Returns tensor [2] with [P(Real), P(Fake)].
    """
    with torch.no_grad():
        out_orig = model(tensor)
        probs_orig = torch.softmax(out_orig, dim=1)
        if use_tta:
            flipped_tensor = torch.flip(tensor, dims=[3])
            out_flip = model(flipped_tensor)
            probs_flip = torch.softmax(out_flip, dim=1)
            probs = (probs_orig + probs_flip) / 2.0
        else:
            probs = probs_orig
    return probs[0].cpu()

def predict_reliable(model, preprocess_fn, image: Image.Image, device="cpu",
                     mode: str = "combined", face_weight: float = 0.6):
    """
    Comprehensive prediction routine supporting:
    - Input quality validation
    - Face detection via YuNet / Haar with multi-face support
    - Configurable modes: 'combined', 'full_image', 'face_only'
    - TTA (Horizontal Flip)
    - Returns: probs tensor [2], analysis_meta dict
    """
    meta = {
        "faces_detected": 0,
        "face_boxes": [],
        "face_confidences": [],
        "mode_used": mode,
        "quality_ok": True,
        "quality_message": "OK",
        "input_resolution": f"{image.width}x{image.height}",
        "raw_probs": None
    }

    is_ok, reason = check_image_quality(image)
    if not is_ok:
        meta["quality_ok"] = False
        meta["quality_message"] = reason
        # Return neutral uninformative probability
        return torch.tensor([0.5, 0.5]), meta

    # 1. Full image tensor & prediction
    full_tensor = preprocess_fn(image).unsqueeze(0).to(device)
    full_prob = predict_single_tensor(model, full_tensor, use_tta=True)

    if mode == "full_image":
        meta["raw_probs"] = full_prob.tolist()
        return full_prob, meta

    # 2. Detect faces
    detector = get_face_detector()
    faces = detector.detect_faces(image)
    meta["faces_detected"] = len(faces)
    meta["face_boxes"] = [f["box"] for f in faces]
    meta["face_confidences"] = [f["confidence"] for f in faces]

    if len(faces) == 0:
        # Fallback to full image
        meta["raw_probs"] = full_prob.tolist()
        return full_prob, meta

    # 3. Evaluate detected faces
    face_probs = []
    for face_info in faces:
        face_img = face_info["crop"]
        f_tensor = preprocess_fn(face_img).unsqueeze(0).to(device)
        f_prob = predict_single_tensor(model, f_tensor, use_tta=True)
        face_probs.append(f_prob)

    avg_face_prob = torch.mean(torch.stack(face_probs), dim=0)

    if mode == "face_only":
        meta["raw_probs"] = avg_face_prob.tolist()
        return avg_face_prob, meta

    # 4. Combined ensemble
    combined_prob = face_weight * avg_face_prob + (1.0 - face_weight) * full_prob
    meta["raw_probs"] = combined_prob.tolist()
    return combined_prob, meta
