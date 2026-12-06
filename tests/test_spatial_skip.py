import torch

from src.models.spatial_branch import SpatialBranch, SpatialSkipDecoder


def test_spatial_skip_preserves_parent_initially_and_learns():
    branch = SpatialBranch(4, 3)
    skip = SpatialSkipDecoder(8, 4, 3)
    images = torch.randn(1, 3, 32, 48)
    context = torch.randn(1, 8, 2, 3)
    half, quarter = branch.features(images)
    torch.testing.assert_close(branch[-1](quarter), branch(images), rtol=0, atol=0)
    correction = skip(context, half, quarter)
    assert correction.shape == (1, 3, 16, 24)
    assert torch.count_nonzero(correction) == 0
    correction.mean().backward()
    assert skip.output.weight.grad.abs().sum() > 0
