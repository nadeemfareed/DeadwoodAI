"""Small U-Net and masked generalized cross entropy for provisional labels."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs), nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs), nn.ReLU(inplace=True),
        )


class WoodUNet(nn.Module):
    """Three downsampling stages with bilinear skip-connected decoding."""

    def __init__(self, base_channels=16, in_channels=3):
        super().__init__()
        if base_channels < 8 or base_channels % 8:
            raise ValueError("base_channels must be a positive multiple of eight")
        if in_channels < 3:
            raise ValueError("U-Net inputs must include the three RGB channels")
        self.base_channels = base_channels
        self.in_channels = in_channels
        widths = [base_channels * factor for factor in (1, 2, 4, 8)]
        self.encoders = nn.ModuleList([
            ConvBlock(in_channels, widths[0]), ConvBlock(widths[0], widths[1]),
            ConvBlock(widths[1], widths[2]), ConvBlock(widths[2], widths[3]),
        ])
        self.decoders = nn.ModuleList([
            ConvBlock(widths[3] + widths[2], widths[2]),
            ConvBlock(widths[2] + widths[1], widths[1]),
            ConvBlock(widths[1] + widths[0], widths[0]),
        ])
        self.classifier = nn.Conv2d(widths[0], 2, 1)

    def forward(self, image):
        skips = []
        x = image
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.encoders[-1](x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat((x, skip), dim=1))
        return self.classifier(x)


def masked_gce(logits, labels, weights=None, *, q=0.7):
    """Class-balanced GCE. q=0 recovers weighted cross entropy.

    255 pixels carry no gradient. q>0 reduces the influence of labels for
    which the model assigns very low probability. This addresses random
    label errors, while reviewed examples are still needed for systematic
    confusions such as paths and shadows.
    """
    if not 0 <= q <= 1:
        raise ValueError("q must lie in [0, 1]")
    valid = labels != 255
    if torch.any(valid & ((labels < 0) | (labels > 1))):
        raise ValueError("Labels must be 0, 1 or 255")
    if not valid.any():
        return logits.sum() * 0
    targets = labels.clamp(0, 1).long()
    log_probability = F.log_softmax(logits, dim=1).gather(1, targets[:, None]).squeeze(1)
    losses = -log_probability if q == 0 else -torch.expm1(q * log_probability) / q
    if weights is not None:
        losses = losses * weights
    means = [losses[valid & (labels == value)].mean() for value in (0, 1)
             if (valid & (labels == value)).any()]
    return torch.stack(means).mean()
