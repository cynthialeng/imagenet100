"""Small ConvNeXt-style classifier.

Inspired by Liu et al., A ConvNet for the 2020s (2022):
https://arxiv.org/abs/2201.03545
This is a small adaptation for 32x32 images, not the published ConvNeXt-Tiny.
No pretrained weights or model downloads are used.
"""

import torch
from torch import nn

from training.model import NUM_CLASSES


class ChannelLayerNorm(nn.Module):
    """LayerNorm across channels at each spatial position of an NCHW tensor."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, images):
        return self.norm(images.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # A separate spatial filter per channel, followed by channel mixing.
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.expand = nn.Linear(channels, 4 * channels)
        self.activation = nn.GELU()
        self.project = nn.Linear(4 * channels, channels)
        self.scale = nn.Parameter(torch.full((channels,), 1e-6))

    def forward(self, features):
        residual = features
        features = self.depthwise(features).permute(0, 2, 3, 1)
        features = self.project(self.activation(self.expand(self.norm(features))))
        features = (self.scale * features).permute(0, 3, 1, 2)
        return residual + features


class SmallConvNeXt(nn.Module):
    """Three stages, widths 24/48/96, with two residual blocks per stage."""

    def __init__(self):
        super().__init__()
        # Preserve resolution initially: ImageNet's 4x4 patch stem is too
        # aggressive for this small-input experiment.
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1), ChannelLayerNorm(24))
        layers = []
        for index, channels in enumerate((24, 48, 96)):
            if index:
                layers.extend((ChannelLayerNorm(channels // 2),
                               nn.Conv2d(channels // 2, channels, 2, stride=2)))
            layers.extend((ConvNeXtBlock(channels), ConvNeXtBlock(channels)))
        self.stages = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(96, eps=1e-6)
        self.classifier = nn.Linear(96, NUM_CLASSES)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, images):
        features = self.stages(self.stem(images))
        return self.classifier(self.norm(features.mean(dim=(2, 3))))


def build_model(name, seed):
    if name not in ("convnext", "mlp", "fixed_fusion"):
        raise ValueError(f"Unknown model: {name}")
    if name == "convnext":
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return SmallConvNeXt()
    from training.hw3.train import build_model as build_baseline
    return build_baseline("mlp_only" if name == "mlp" else "fixed_fusion", seed, pooling="max")


if __name__ == "__main__":
    model = build_model("convnext", 42)
    with torch.no_grad():
        scores = model(torch.rand(2, 3, 32, 32))
    print(model)
    print("Output:", tuple(scores.shape))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
