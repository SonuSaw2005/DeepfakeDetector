import cv2
import numpy as np
import torch
from PIL import Image
from inference.reliability_utils import predict_reliable, categorize_probability, STANDARD_PREPROCESS

def analyze_video(video_path: str, model, preprocess_fn=STANDARD_PREPROCESS,
                  num_samples: int = 16, aggregation: str = "median",
                  threshold: float = 0.50, mode: str = "combined", device: str = "cpu"):
    """
    Robust video deepfake analysis:
    - Representative sampling across full video duration
    - Discards blank, black, and corrupt frames
    - Evaluates face detection per frame
    - Aggregates frame probabilities using median, mean, or trimmed mean
    - Computes inter-frame variance and flags high uncertainty
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "success": False,
            "error": "Failed to open video file.",
            "preview_frame": None
        }

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if total_frames <= 0:
        cap.release()
        return {
            "success": False,
            "error": "Video contains 0 readable frames.",
            "preview_frame": None
        }

    sample_count = min(total_frames, max(4, num_samples))
    target_indices = np.linspace(0, total_frames - 1, num=sample_count, dtype=int)

    extracted_frames = []

    # Fast direct seeking per target frame to prevent decoding thousands of frames on CPU
    for idx in target_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame_bgr = cap.read()
        if not ret or frame_bgr is None:
            continue
        # Check frame quality: skip black / zero-contrast frames
        if frame_bgr.std() >= 4.0:
            # Downscale giant 4K frames to max 1920px for CPU safety
            h_f, w_f = frame_bgr.shape[:2]
            if max(h_f, w_f) > 1920:
                scale_f = 1920.0 / max(h_f, w_f)
                frame_bgr = cv2.resize(frame_bgr, (int(w_f * scale_f), int(h_f * scale_f)))

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            extracted_frames.append((int(idx), pil_img))

    cap.release()

    if not extracted_frames:
        return {
            "success": False,
            "error": "No usable non-blank frames could be extracted from video.",
            "preview_frame": None
        }

    frame_fake_probs = []
    frame_faces_counts = []
    evaluated_frames = []

    for idx, frame_img in extracted_frames:
        probs, meta = predict_reliable(model, preprocess_fn, frame_img, device=device, mode=mode)
        if meta["quality_ok"]:
            fake_p = probs[1].item()
            frame_fake_probs.append(fake_p)
            frame_faces_counts.append(meta["faces_detected"])
            evaluated_frames.append((idx, frame_img, fake_p, meta["faces_detected"]))

    if not frame_fake_probs:
        return {
            "success": False,
            "error": "All extracted frames failed image quality checks.",
            "preview_frame": None
        }

    probs_arr = np.array(frame_fake_probs)
    mean_val = float(np.mean(probs_arr))
    median_val = float(np.median(probs_arr))
    std_val = float(np.std(probs_arr))

    # Robust aggregation selection
    if aggregation == "median":
        agg_prob = median_val
    elif aggregation == "mean":
        agg_prob = mean_val
    elif aggregation == "robust_trimmed":
        # 10% trimmed mean
        trim_k = max(1, int(len(probs_arr) * 0.1))
        if len(probs_arr) > 4:
            sorted_p = np.sort(probs_arr)
            agg_prob = float(np.mean(sorted_p[trim_k:-trim_k]))
        else:
            agg_prob = median_val
    else:
        agg_prob = median_val

    # Frame variance penalty: high variance signals inconsistency across time
    high_variance = std_val > 0.20

    info = categorize_probability(agg_prob, threshold=threshold)

    if high_variance:
        # If frames strongly contradict each other, downgrade confidence
        if info["verdict"] in ["Deepfake", "Real"]:
            info["verdict"] = "Likely " + info["verdict"]
            info["confidence"] = "Medium"
        elif info["verdict"] in ["Likely Deepfake", "Likely Real"]:
            info["verdict"] = "Inconclusive"
            info["confidence"] = "Low"
        info["details"] += f" Note: High inter-frame variance detected (σ={std_val:.2f})."

    # Select representative frame: one closest to the median prediction with faces
    sorted_by_face_and_dist = sorted(
        evaluated_frames,
        key=lambda f: (-f[3], abs(f[2] - median_val))
    )
    preview_frame = sorted_by_face_and_dist[0][1] if sorted_by_face_and_dist else extracted_frames[0][1]

    return {
        "success": True,
        "verdict": info["verdict"],
        "confidence": info["confidence"],
        "emoji": info["emoji"],
        "details": info["details"],
        "disclaimer": info["disclaimer"],
        "real_prob": 1.0 - agg_prob,
        "fake_prob": agg_prob,
        "threshold": threshold,
        "aggregation_used": aggregation,
        "frames_analyzed": len(frame_fake_probs),
        "frames_sampled": len(extracted_frames),
        "total_video_frames": total_frames,
        "video_fps": fps,
        "mean_fake_prob": mean_val,
        "median_fake_prob": median_val,
        "std_dev": std_val,
        "high_variance": high_variance,
        "total_faces_found": sum(frame_faces_counts),
        "preview_frame": preview_frame
    }
