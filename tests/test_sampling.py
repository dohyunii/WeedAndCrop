"""Check routing, class eligibility, and reproducibility of native patch selection."""

from collections import Counter

import numpy as np
import pytest

from src.data.sampling import SamplingPolicy, load_sampling_policy, sample_patch
from src.data.tiling import Tile, sample_training_tile


WEED = SamplingPolicy(weed_probability=1.0, random_probability=0.0)
CROP = SamplingPolicy(random_probability=0.0, crop_dominant_probability=1.0)


def test_small_weed_targets_eight_connected_regions_and_falls_back():
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[0:9, 0:9] = 2
    mask[24, 25] = mask[25, 26] = 2
    policy = SamplingPolicy(weed_probability=1, random_probability=0, max_weed_component_pixels=2)
    chosen = sample_patch(mask, 8, np.random.default_rng(42), policy)
    assert chosen.achieved == "small_weed" and not chosen.fallback
    assert np.count_nonzero(mask[chosen.tile.source_slices(mask.shape)] == 2) == 2
    mask[24, 25] = mask[25, 26] = 255
    chosen = sample_patch(mask, 8, np.random.default_rng(42), policy)
    assert chosen.requested == "small_weed" and chosen.achieved == "random"
    assert chosen.fallback_reason == "no_small_weed_component"


def test_uniform_policy_preserves_phase2_rng_sequence() -> None:
    mask = np.zeros((20, 30), dtype=np.uint8)
    legacy_rng = np.random.default_rng(19)
    phase3_rng = np.random.default_rng(19)
    uniform = load_sampling_policy("uniform")
    for _ in range(20):
        decision = sample_patch(mask, (8, 13), phase3_rng, uniform)
        assert decision.tile == sample_training_tile(mask, (8, 13), legacy_rng)
        assert decision.requested == decision.achieved == "random"
        assert not decision.fallback and not decision.fallback_reason


def test_requested_routes_are_seeded_and_use_configured_mixture() -> None:
    mask = np.array([[0, 1], [2, 255]], dtype=np.uint8)
    original = mask.copy()
    policy = load_sampling_policy("class_aware")

    def draws(seed: int):
        rng = np.random.default_rng(seed)
        return [sample_patch(mask, 1, rng, policy) for _ in range(1000)]

    decisions = draws(14)
    assert draws(14) == decisions
    counts = Counter(decision.requested for decision in decisions)
    assert counts.keys() == {"weed", "random", "crop_dominant"}
    assert abs(counts["weed"] / len(decisions) - 0.5) < 0.05
    assert abs(counts["random"] / len(decisions) - 0.3) < 0.05
    assert abs(counts["crop_dominant"] / len(decisions) - 0.2) < 0.05
    np.testing.assert_array_equal(mask, original)


def test_weed_request_contains_border_weed_and_supports_oversize() -> None:
    mask = np.zeros((4, 6), dtype=np.uint8)
    mask[-1, -1] = 2
    rng = np.random.default_rng(11)
    decision = sample_patch(mask, (2, 9), rng, WEED)
    assert decision.tile == Tile(2, 0, 2, 9)
    assert decision.achieved == "weed" and not decision.fallback
    assert np.count_nonzero(mask[decision.tile.source_slices(mask.shape)] == 2) == 1


def test_crop_threshold_excludes_ignore_and_padding() -> None:
    mask = np.full((4, 6), 255, dtype=np.uint8)
    mask[0, :4] = [1, 1, 0, 0]
    policy = SamplingPolicy(random_probability=0.0, crop_dominant_probability=1.0,
                           min_crop_fraction=0.5, max_weed_fraction=0.0)
    decision = sample_patch(mask, (8, 10), np.random.default_rng(3), policy)
    assert decision.tile == Tile(0, 0, 8, 10)
    assert decision.achieved == "crop_dominant" and not decision.fallback


@pytest.mark.parametrize(("policy", "expected"), [(WEED, "no_weed_pixels"), (CROP, "no_crop_pixels")])
def test_missing_class_records_uniform_fallback(policy: SamplingPolicy, expected: str) -> None:
    mask = np.full((8, 9), 255, dtype=np.uint8)
    decision = sample_patch(mask, 4, np.random.default_rng(3), policy)
    assert decision.achieved == "random" and decision.fallback
    assert decision.fallback_reason == expected


def test_crop_request_rejects_candidate_with_excess_weed() -> None:
    mask = np.ones((9, 9), dtype=np.uint8)
    mask[-1] = 2
    decision = sample_patch(mask, 9, np.random.default_rng(15), CROP)
    assert decision.requested == "crop_dominant" and decision.achieved == "random"
    assert decision.fallback_reason == "no_eligible_crop_candidate"


@pytest.mark.parametrize("fields", [
    {"weed_probability": 0.5}, {"min_crop_fraction": np.inf}, {"crop_attempts": 0},
    {"max_weed_fraction": -0.1}, {"random_probability": True},
])
def test_invalid_configuration_is_rejected(fields: dict) -> None:
    with pytest.raises(ValueError):
        SamplingPolicy(**fields)


def test_accessing_unknown_yaml_profile_shows_name() -> None:
    with pytest.raises(ValueError, match="profile 'typo'"):
        load_sampling_policy("typo")
