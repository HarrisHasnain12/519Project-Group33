"""ResNet-18 built from scratch (no pretrained weights), with optional skip connections."""

import torch
from torch import nn


def conv_bn(in_channels, out_channels, kernel_size=3, stride=1):
    """A convolution followed by batch norm (which makes a conv bias unnecessary)."""
    # padding of kernel_size // 2 keeps the image size when stride is 1
    return [
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    ]


class BasicBlock(nn.Module):
    """Two 3x3 convolutions, with a skip connection around them if use_skip."""

    def __init__(self, in_channels, out_channels, stride, use_skip):
        super().__init__()
        self.use_skip = use_skip
        self.res = nn.Sequential(
            *conv_bn(in_channels, out_channels, stride=stride),
            nn.ReLU(),
            *conv_bn(out_channels, out_channels),
        )

        # If the block changes the shape, a 1x1 conv makes the skip's shape match
        self.shortcut = nn.Identity()
        if use_skip and (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(*conv_bn(in_channels, out_channels, 1, stride))

    def forward(self, x):
        out = self.res(x)
        if self.use_skip:  # add the block's input to its output
            out = out + self.shortcut(x)
        return torch.relu(out)


class ResNet18Classifier(nn.Module):
    """ResNet-18: a stem, 4 stages of 2 blocks each, and a linear classifier.

    Input: normalized images (batch, 3, 128, 96). Output: logits (batch, num_classes).
    """

    def __init__(self, num_classes, use_skip=True):
        super().__init__()

        def stage(in_channels, out_channels, stride):
            return nn.Sequential(
                BasicBlock(in_channels, out_channels, stride, use_skip),
                BasicBlock(out_channels, out_channels, 1, use_skip),
            )

        # Shapes below are (channels, height, width)
        self.stem = nn.Sequential(  # (3, 128, 96) -> (64, 32, 24)
            *conv_bn(3, 64, kernel_size=7, stride=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        # Stages 2-4 halve the image size and double the channels
        self.stages = nn.Sequential(
            stage(64, 64, stride=1),     # -> (64, 32, 24)
            stage(64, 128, stride=2),    # -> (128, 16, 12)
            stage(128, 256, stride=2),   # -> (256, 8, 6)
            stage(256, 512, stride=2),   # -> (512, 4, 3)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # average each feature map to a single value
            nn.Flatten(),
            nn.Linear(512, num_classes),  # one score per class
        )

    def forward(self, images):
        return self.head(self.stages(self.stem(images)))
