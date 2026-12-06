"""ResNet34 encoder and U-Net decoder for crop and weed segmentation."""

from collections.abc import Sequence
from math import gcd

from torch import Tensor, cat, nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    """Refine features with batch-size-independent decoder normalization."""
    groups = gcd(out_channels, 8)
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels),
        nn.ReLU(inplace=True),
    )


class _UNetDecoder(nn.Module):
    """Fuse four encoder skips and refine a full-resolution feature map."""

    def __init__(self, widths: tuple[int, ...]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            _double_conv(previous + skip_width, current)
            for previous, skip_width, current in zip((512, *widths[:3]), (256, 128, 64, 64), widths[:4], strict=True)
        )
        self.refine = _double_conv(widths[-2], widths[-1])

    def forward(self, deep: Tensor, skips: tuple[Tensor, Tensor, Tensor, Tensor], output_size: tuple[int, int]) -> Tensor:
        features = deep
        for block, skip in zip(self.blocks, skips, strict=True):
            features = F.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            features = block(cat((features, skip), dim=1))
        features = F.interpolate(features, size=output_size, mode="bilinear", align_corners=False)
        return self.refine(features)


class ResNet34UNet(nn.Module):
    """Predict per-class logits on the original RGB input grid.

    The Torchvision encoder defaults to ImageNet weights. Pass ``weights=None``
    for offline checks or before restoring a complete segmentation checkpoint.
    Decoder widths run from the coarsest skip stage to full resolution.
    """

    def __init__(
        self,
        *,
        num_classes: int = 3,
        weights: str | ResNet34_Weights | None = "DEFAULT",
        decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
    ) -> None:
        super().__init__()
        if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        widths = tuple(decoder_channels)
        if len(widths) != 5 or any(not isinstance(w, int) or isinstance(w, bool) or w < 1 for w in widths):
            raise ValueError("decoder_channels must contain five positive integer widths")
        try:
            encoder_weights = ResNet34_Weights.verify(weights)
        except (KeyError, TypeError) as exc:
            raise ValueError("ResNet34 weights must be DEFAULT, IMAGENET1K_V1, or None") from exc

        self.encoder = resnet34(weights=encoder_weights)
        self.encoder.fc = nn.Identity()
        self.decoder = _UNetDecoder(widths)
        self.head = nn.Conv2d(widths[-1], num_classes, kernel_size=1)

    def forward(self, image: Tensor) -> Tensor:
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 1:
            raise ValueError("Expected an RGB tensor of shape B × 3 × H × W")
        encoder = self.encoder
        stem = encoder.relu(encoder.bn1(encoder.conv1(image)))
        stage1 = encoder.layer1(encoder.maxpool(stem))
        stage2 = encoder.layer2(stage1)
        stage3 = encoder.layer3(stage2)
        deep = encoder.layer4(stage3)
        decoded = self.decoder(deep, (stage3, stage2, stage1, stem), image.shape[-2:])
        return self.head(decoded)
