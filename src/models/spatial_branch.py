"""Local RGB features for native-grid segmentation."""

from torch import nn
from torch.nn import functional as F
import torch


class SpatialBranch(nn.Sequential):
    """Predict a residual on a stride-four feature grid."""

    def __init__(self, channels: int, num_classes: int):
        super().__init__(
            nn.Conv2d(3, channels, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, num_classes, 1),
        )
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)

    def features(self, images):
        half = self[1](self[0](images))
        quarter = self[5](self[4](self[3](self[2](half))))
        return half, quarter


class SpatialSkipDecoder(nn.Module):
    """Fuse transformer context with stride-four and stride-two CNN features."""

    def __init__(self, context_channels: int, spatial_channels: int, num_classes: int):
        super().__init__()
        self.context = nn.Conv2d(context_channels, spatial_channels, 1)
        self.quarter = nn.Sequential(nn.Conv2d(2 * spatial_channels, spatial_channels, 3, padding=1), nn.GELU())
        self.fuse_half = nn.Sequential(nn.Conv2d(2 * spatial_channels, spatial_channels, 3, padding=1), nn.GELU())
        self.output = nn.Conv2d(spatial_channels, num_classes, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, context, half, quarter):
        context = F.interpolate(self.context(context), size=quarter.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.quarter(torch.cat((context, quarter), dim=1))
        fused = F.interpolate(fused, size=half.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.fuse_half(torch.cat((fused, half), dim=1)))
