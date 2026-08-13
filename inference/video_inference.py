import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image

# 🔄 Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = EfficientNet_B0_Weights.IMAGENET1K_V1
model = efficientnet_b0(weights=weights)
num_features = model.classifier[1].in_features
model.classifier = torch.nn.Sequential(
    torch.nn.Dropout(0.4),
    torch.nn.Linear(num_features, 2)
)
model.load_state_dict(torch.load("models/best_model-v3.pt", map_location=device))
model = model.to(device)
model.eval()

# 📦 Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 🎥 Extract N frames
def extract_frames(video_path, num_frames=10):
    frames = []
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indexes = np.linspace(0, total - 1, num=num_frames, dtype=int)
    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        if i in indexes:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames

try:
    from inference.reliability_utils import predict_reliable, get_threat_zone
except ModuleNotFoundError:
    from reliability_utils import predict_reliable, get_threat_zone

# 🔍 Predict
def predict_video(video_path):
    frames = extract_frames(video_path)
    if not frames:
        return None, None, None
    all_probs = []
    for frame in frames:
        prob = predict_reliable(model, transform, frame, device=device)
        all_probs.append(prob)
    avg_prob = torch.mean(torch.stack(all_probs), dim=0)
    fake_prob = avg_prob[1].item()
    label, info, emoji = get_threat_zone(fake_prob)
    return label, info, avg_prob.numpy()

# 🚀 Run on folder
video_folder = "videos_to_predict"
if not os.path.exists(video_folder):
    os.makedirs(video_folder, exist_ok=True)
    print(f"[Folder Created] Created folder '{video_folder}'. Please place some videos in it for inference.")
else:
    files = os.listdir(video_folder)
    videos = [f for f in files if f.lower().endswith((".mp4", ".mov"))]
    if not videos:
        print(f"[Folder Empty] Folder '{video_folder}' contains no MP4 or MOV videos.")
    for vid in videos:
        path = os.path.join(video_folder, vid)
        label, info, prob = predict_video(path)
        if label is None:
            print(f"{vid}: [Error] Error reading video or extracting frames")
        else:
            print(f"{vid}: {label} | Details: {info} | Raw Probs -> Real: {prob[0]:.3f}, Fake: {prob[1]:.3f}")
