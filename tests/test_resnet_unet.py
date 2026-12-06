"""Verify ResNet34 U-Net geometry and gradients with local random weights."""

import pytest
import torch
from torchvision.models import ResNet34_Weights, resnet34

from src.models import resnet_unet


SMOKE_WIDTHS = (32, 24, 16, 12, 8)


@pytest.fixture(autouse=True)
def limit_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_odd_rectangular_input_returns_original_grid() -> None:
    model = resnet_unet.ResNet34UNet(num_classes=5, weights=None, decoder_channels=SMOKE_WIDTHS).eval()
    with torch.inference_mode():
        logits = model(torch.randn(1, 3, 65, 79))
    assert logits.shape == (1, 5, 65, 79)
    assert torch.isfinite(logits).all()


def test_backward_reaches_encoder_and_decoder() -> None:
    torch.manual_seed(42)
    model = resnet_unet.ResNet34UNet(weights=None, decoder_channels=SMOKE_WIDTHS)
    image = torch.randn(2, 3, 32, 48)
    target = torch.randint(3, (2, 32, 48))
    torch.nn.functional.cross_entropy(model(image), target).backward()
    for parameter in (
        model.encoder.conv1.weight,
        model.encoder.layer4[-1].conv2.weight,
        model.decoder.blocks[0][0].weight,
        model.head.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.count_nonzero() > 0
    assert not tuple(model.encoder.fc.parameters())


def test_default_resolves_to_official_imagenet_weights_without_network(monkeypatch) -> None:
    requested = []

    def offline_builder(*, weights):
        requested.append(weights)
        return resnet34(weights=None)

    monkeypatch.setattr(resnet_unet, "resnet34", offline_builder)
    resnet_unet.ResNet34UNet(decoder_channels=SMOKE_WIDTHS)
    assert requested == [ResNet34_Weights.IMAGENET1K_V1]


@pytest.mark.parametrize("kwargs", ({"num_classes": 0}, {"decoder_channels": (8, 16)}, {"weights": "invalid"}))
def test_rejects_invalid_model_configuration(kwargs) -> None:
    with pytest.raises(ValueError):
        resnet_unet.ResNet34UNet(**kwargs)
