"""Loads the trained weights and scores one photo."""
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import DeepfakeCNN

HERE = Path(__file__).resolve().parent


def load_model():
    net = DeepfakeCNN()
    net.load_state_dict(torch.load(HERE / "deepfake_cnn_v1.pth", map_location="cpu", weights_only=True))
    return net.eval()                                    # eval mode: dropout off


def fake_score(net, image_bytes):
    """Same steps as in training: resize to 128x128, scale the pixels to -1..1, run the network."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((128, 128), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255 - 0.5) / 0.5
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        return 1 - net(x).item()                         # the network gives P(real)
