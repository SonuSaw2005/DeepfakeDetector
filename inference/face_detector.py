import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent

class FaceDetector:
    """
    Robust, multi-backend face detector.
    Primary backend: OpenCV YuNet (cv2.FaceDetectorYN) - Fast, deep-learning based.
    Fallback backend: Haar Cascade (for OpenCV 4.x legacy environments).
    Graceful fallback: Returns empty list if no detector or model is available.
    """
    def __init__(self, model_path="models/face_detection_yunet.onnx", conf_threshold=0.5):
        self.conf_threshold = conf_threshold
        self.yunet = None
        self.haar_cascade = None
        self.backend = "none"

        # Resolve relative model path against project root if needed
        if not os.path.isabs(model_path):
            candidate = BASE_DIR / model_path
            if candidate.exists():
                model_path = str(candidate)

        # 1. Try initializing YuNet
        if os.path.exists(model_path) and hasattr(cv2, 'FaceDetectorYN'):
            try:
                # Initialize with placeholder size; setInputSize will be called dynamically
                self.yunet = cv2.FaceDetectorYN.create(
                    model_path, "", (320, 320), score_threshold=conf_threshold, nms_threshold=0.3
                )
                self.backend = "yunet"
            except Exception as e:
                print(f"[FaceDetector] YuNet initialization failed: {e}")
                self.yunet = None

        # 2. Fallback to Haar cascade if YuNet unavailable and Haar exists (OpenCV 4)
        if self.backend == "none" and hasattr(cv2, 'CascadeClassifier'):
            try:
                cascade_path = os.path.join(getattr(cv2, 'data', None).haarcascades, 'haarcascade_frontalface_default.xml')
                if os.path.exists(cascade_path):
                    cascade = cv2.CascadeClassifier(cascade_path)
                    if not cascade.empty():
                        self.haar_cascade = cascade
                        self.backend = "haar"
            except Exception:
                self.haar_cascade = None

    def detect_faces(self, image: Image.Image, padding: float = 0.25, max_detect_dim: int = 640):
        """
        Detect faces in a PIL Image.
        Returns a list of dicts:
            [
                {
                    "box": (x1, y1, x2, y2),
                    "confidence": float,
                    "crop": PIL.Image
                },
                ...
            ]
        """
        img_np = np.array(image)
        if img_np.ndim == 2:
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        elif img_np.shape[2] == 4:
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
        else:
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        h, w = img_bgr.shape[:2]
        detected = []

        if self.backend == "yunet" and self.yunet is not None:
            try:
                # Scale image for detection efficiency
                scale = 1.0
                if max(h, w) > max_detect_dim:
                    scale = max_detect_dim / float(max(h, w))
                    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
                    detect_img = cv2.resize(img_bgr, (nw, nh))
                else:
                    nw, nh = w, h
                    detect_img = img_bgr

                self.yunet.setInputSize((nw, nh))
                _, faces = self.yunet.detect(detect_img)

                if faces is not None:
                    for face in faces:
                        # Box in scaled coordinates
                        sx, sy, sw, sh = face[0:4]
                        conf = float(face[-1])
                        # Map back to original resolution
                        ox, oy = int(sx / scale), int(sy / scale)
                        ow, oh = int(sw / scale), int(sh / scale)

                        if ow < 20 or oh < 20:
                            continue

                        # Add padding
                        pw, ph = int(ow * padding), int(oh * padding)
                        x1 = max(0, ox - pw)
                        y1 = max(0, oy - ph)
                        x2 = min(w, ox + ow + pw)
                        y2 = min(h, oy + oh + ph)

                        crop_bgr = img_bgr[y1:y2, x1:x2]
                        if crop_bgr.size > 0:
                            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                            detected.append({
                                "box": (x1, y1, x2, y2),
                                "confidence": conf,
                                "crop": Image.fromarray(crop_rgb)
                            })
            except Exception as e:
                print(f"[FaceDetector] YuNet detection error: {e}")

        elif self.backend == "haar" and self.haar_cascade is not None:
            try:
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                faces = self.haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                for (x, y, fw, fh) in faces:
                    pw, ph = int(fw * padding), int(fh * padding)
                    x1 = max(0, x - pw)
                    y1 = max(0, y - ph)
                    x2 = min(w, x + fw + pw)
                    y2 = min(h, y + fh + ph)
                    crop_bgr = img_bgr[y1:y2, x1:x2]
                    if crop_bgr.size > 0:
                        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                        detected.append({
                            "box": (x1, y1, x2, y2),
                            "confidence": 0.8,
                            "crop": Image.fromarray(crop_rgb)
                        })
            except Exception as e:
                print(f"[FaceDetector] Haar detection error: {e}")

        # Sort detected faces by area descending (largest face first)
        detected.sort(key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]), reverse=True)
        return detected

# Global default instance
_default_detector = None

def get_face_detector():
    global _default_detector
    if _default_detector is None:
        _default_detector = FaceDetector()
    return _default_detector
