"""The CNN, exactly as trained: 4 convolution blocks, then 3 dense layers and a sigmoid."""
import torch.nn as nn


def conv_block(c_in, c_out, dropout=0.0):
    """(Conv 3x3 -> BatchNorm -> ReLU) twice, then MaxPool halves the picture size."""
    layers = [
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2)]
    if dropout:
        layers.append(nn.Dropout2d(p=dropout))
    return layers


class DeepfakeCNN(nn.Module):
    """Input: 3 x 128 x 128 photo. Output: probability that the photo is REAL."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            *conv_block(3, 32), *conv_block(32, 64, 0.1), *conv_block(64, 128, 0.2), *conv_block(128, 256))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512), nn.ReLU(inplace=True), nn.Dropout(p=0.5),
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(p=0.3),
            nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, x):
        return self.classifier(self.features(x))
