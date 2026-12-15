"""Small CNN for 32x32 images (MedMNIST sites padded from 28x28, or CIFAR-10).

No BatchNorm on purpose: BatchNorm running statistics are buffers that do not
average cleanly across workers. Every entry in the state dict is a trainable
float tensor, so aggregation is plain arithmetic on parameters.
"""

import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 32 -> 16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 -> 8
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 128), nn.ReLU(), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(seed=0, num_classes=10):
    """Same seed -> same initial weights on every machine.

    medmnist6 uses 41 classes: one shared output layer in which each site owns its own
    label range (see data.MEDMNIST_SITES), so it acts as per-site heads on a shared backbone.
    """
    torch.manual_seed(seed)
    return SmallCNN(num_classes)


def num_classes_of(state):
    """Output size of a SmallCNN state dict, so a worker can rebuild the right model."""
    return state["classifier.3.weight"].shape[0]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
