import os
from pathlib import Path
import torch
from torchvision.models import efficientnet_b0

BASE_DIR = Path(__file__).resolve().parent.parent

def load_detector_model(model_path="models/best_model-v3.pt", device="cpu"):
    """
    Loads the trained deepfake detector model with the EXACT architecture used during training:
        Backbone: EfficientNet-B0
        Classifier:
            (0): Dropout(p=0.4, inplace=False)
            (1): Linear(in_features=1280, out_features=2, bias=True)
        Class Order:
            Index 0: Real
            Index 1: Deepfake
    """
    device = torch.device(device)
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(0.4),
        torch.nn.Linear(in_features, 2)
    )

    # Resolve relative paths against project root if needed
    if not os.path.isabs(model_path):
        candidate = BASE_DIR / model_path
        if candidate.exists():
            model_path = str(candidate)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

