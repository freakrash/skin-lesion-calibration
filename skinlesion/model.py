"""ResNet-18 adapted to 28x28 inputs, trained from scratch (no pretrained weights).

The standard ImageNet stem (7x7 stride-2 convolution followed by max-pooling)
would shrink a 28-pixel image to 7 pixels before the first residual block. It
is replaced by a 3x3 stride-1 convolution with no pooling, the same adaptation
the MedMNIST benchmark uses.
"""
import torch.nn as nn
import torchvision


def build_model(n_classes: int) -> nn.Module:
    model = torchvision.models.resnet18(weights=None, num_classes=n_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model
