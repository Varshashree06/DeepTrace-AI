"""EfficientNet-B0 architecture (as in the training notebook) and strict checkpoint loading."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.models import efficientnet_b0

CHECKPOINT = Path(__file__).parent / "models" / "best_model.pth"
# Fingerprint of the trained checkpoint supplied with this project.
SHA256 = "5a78f315205a887e3eda941b417c643de0627b7e45437bb14cb2b62876206f50"


class DeepTraceCNN(nn.Module):
    """EfficientNet-B0 with a single-logit head. sigmoid(logit) is the FAKE score."""

    def __init__(self, dropout=0.5):
        super().__init__()
        self.backbone = efficientnet_b0(weights=None)  # weights come from the checkpoint
        features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, 1))

    def forward(self, x):
        return self.backbone(x).squeeze(1)


def load_model(path=CHECKPOINT):
    """Return (model, config, device). Raises instead of ever using untrained weights."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found. Place best_model.pth at: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("best_model.pth differs from the trained checkpoint this app was built for.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # The file stores NumPy scalars, so full unpickling is needed; the hash check above makes it safe.
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = DeepTraceCNN(ckpt["config"]["dropout"])
    model.load_state_dict(ckpt["model_state"], strict=True)
    return model.to(device).eval(), ckpt["config"], device
