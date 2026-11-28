import os
import sys
import torch
from inference.model_utils import load_detector_model
from inference.video_utils import analyze_video
from inference.reliability_utils import STANDARD_PREPROCESS

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_detector_model()

video_folder = "videos_to_predict"
if not os.path.exists(video_folder):
    os.makedirs(video_folder, exist_ok=True)
    print(f"[Folder Created] Created folder '{video_folder}'. Please place some videos in it for inference.")
else:
    files = os.listdir(video_folder)
    videos = [f for f in files if f.lower().endswith((".mp4", ".mov", ".avi"))]
    if not videos:
        print(f"[Folder Empty] Folder '{video_folder}' contains no video files.")
    for vid in videos:
        path = os.path.join(video_folder, vid)
        result = analyze_video(path, model, preprocess_fn=STANDARD_PREPROCESS, aggregation="median", device=device)
        if not result["success"]:
            print(f"{vid}: [Error] {result['error']}")
        else:
            print(f"{vid}: {result['emoji']} {result['verdict']} ({result['confidence']} Confidence)")
            print(f"   Real: {result['real_prob']*100:.1f}% | Fake: {result['fake_prob']*100:.1f}% | σ={result['std_dev']:.2f}")
            print(f"   Frames Analyzed: {result['frames_analyzed']}/{result['frames_sampled']} | Aggregation: {result['aggregation_used']}")
