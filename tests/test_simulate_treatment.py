import numpy as np

from scripts.simulate_treatment import image_context, simulate_alignment, simulate_image


def test_crop_guard_rejects_crop_overlap_and_ignores_unknown_footprints():
    target = np.zeros((32, 32), dtype=np.uint8)
    target[10:14, 10:14] = 2
    target[12, 15] = 1
    target[20, 21] = 255
    prediction = np.zeros_like(target)
    prediction[12, 15] = 1
    for point in ((12, 12), (20, 20), (4, 4)):
        prediction[point] = 2
    result = dict(simulate_image(prediction, target, image_context(target)))

    unguarded, guarded = result[4, -1], result[4, 0]
    assert unguarded["spots"] == 2
    assert unguarded["spots_touching_crop"] == 1
    assert unguarded["small_regions_reached"] == 1
    assert guarded["spots"] == 1
    assert guarded["spots_touching_crop"] == guarded["small_regions_reached"] == 0
    for counts in result.values():
        assert sum(counts[f"{label}_pixels_treated"] for label in ("crop", "weed", "background")) == counts["treated_pixels"]


def test_alignment_shifts_accepted_spot_without_reapplying_crop_guard():
    target = np.zeros((40, 40), dtype=np.uint8)
    target[19:22, 19:22] = 2
    target[20, 26] = target[4, 16] = 1
    target[20, 28] = 255
    prediction = np.zeros_like(target)
    prediction[20, 20] = prediction[4, 12] = 2
    prediction[target == 1] = 1
    context = image_context(target, (4,))
    nominal = dict(simulate_image(prediction, target, context))[4, -1]
    result = dict(simulate_alignment(prediction, target, context, 4, -1))
    assert {key: result[4, -1, 0, 0][key] for key in nominal} == nominal
    assert all(row["spots"] == nominal["spots"] for row in result.values())
    guarded = dict(simulate_alignment(prediction, target, context, 4, 0))
    shifted = guarded[4, 0, 0, 4]
    assert guarded[4, 0, 0, 0]["spots_touching_crop"] == 0
    assert shifted["spots"] == shifted["spots_touching_crop"] == shifted["spots_with_unknown_coverage"] == 1
    assert shifted["ignored_pixels_treated"] == 1
    assert result[4, -1, -8, 0]["out_of_image_pixels_treated"] > 0
