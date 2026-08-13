import os
import torch
import cv2
from PIL import Image
import numpy as np
from torchvision import transforms
from torchvision.models import efficientnet_b0

# === Load model ===
model = efficientnet_b0()
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
model.load_state_dict(torch.load("models/best_model-v3.pt", map_location="cpu"))
model.eval()

from inference.reliability_utils import predict_reliable, get_threat_zone

# === Base Preprocessing ===
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# === Preprocessing with optional noise ===
def distort(image, simulate=True):
    if simulate:
        image = image.resize((224, 224))
        arr = np.array(image).astype(np.uint8)

        if np.random.rand() < 0.5:
            arr = cv2.GaussianBlur(arr, (5, 5), 0)

        if np.random.rand() < 0.5:
            _, arr = cv2.imencode('.jpg', arr, [int(cv2.IMWRITE_JPEG_QUALITY), 40])
            arr = cv2.imdecode(arr, 1)

        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(arr)

    return image

# === Run on test folder ===
def evaluate(folder="realworld_samples/", simulate_noise=True):
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
        print(f"[Folder Created] Created folder '{folder}'. Please place some test files in it and run again.")
        return

    files = os.listdir(folder)
    if not files:
        print(f"[Folder Empty] Folder '{folder}' is empty. Please place some images/videos for evaluation.")
        return

    for file in files:
        path = os.path.join(folder, file)
        if not os.path.isfile(path):
            continue
        try:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                image = Image.open(path).convert("RGB")
                distorted_img = distort(image, simulate=simulate_noise)
                probs = predict_reliable(model, preprocess, distorted_img, device="cpu")
                fake_prob = probs[1].item()
                label, info, emoji = get_threat_zone(fake_prob)
                print(f"{file:<30} -> {label:<25} ({info})")
            elif file.lower().endswith((".mp4", ".mov")):
                cap = cv2.VideoCapture(path)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total <= 0:
                    cap.release()
                    print(f"{file}: [Error] Error reading video")
                    continue
                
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
                    print(f"{file}: [Error] No frames extracted")
                    continue

                all_probs = []
                for frame in frames:
                    distorted_frame = distort(frame, simulate=simulate_noise)
                    prob = predict_reliable(model, preprocess, distorted_frame, device="cpu")
                    all_probs.append(prob)
                
                avg_prob = torch.mean(torch.stack(all_probs), dim=0)
                fake_prob = avg_prob[1].item()
                label, info, emoji = get_threat_zone(fake_prob)
                print(f"{file:<30} -> {label:<25} ({info} avg over {len(frames)} frames)")
                continue
            else:
                print(f"{file}: Unsupported type")
                continue

        except Exception as e:
            print(f"{file}: [Warning] {e}")

# Example use
if __name__ == "__main__":
    evaluate(simulate_noise=True)
