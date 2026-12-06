"""Check Phase 2 label semantics and their reproducibility."""

import pickle

import numpy as np
import pytest
import yaml

from src.data.label_mapping import DEFAULT_LABEL_MAPPING, load_label_mapping
from src.data.taxonomy import load_taxonomy


def test_canonical_mapping_covers_source_ids_and_restores_verified_omissions():
    mapping = load_label_mapping()
    taxonomy = load_taxonomy()
    assert mapping.targets.keys() == taxonomy.labels.keys()
    assert {raw for raw, target in mapping.targets.items() if target == 0} == {0}
    assert all(mapping.targets[raw] == 1 for raw in {14, 19, 20, 21, 25, 93})
    assert all(mapping.targets[raw] == 2 for raw in {40, 46, 53, 82, 95, 99})
    assert all(mapping.targets[raw] == 255 for raw in {16, 17, 22, 23, 28, 43, 55, 73, 90, 92, 97, 98, 255})
    assert mapping.targets[85] == 2
    assert pickle.loads(pickle.dumps(mapping)) == mapping


def test_remapping_returns_independent_bytes_and_preserves_original():
    raw = np.array([[0, 14, 40, 22, 255]], dtype=np.uint16)
    raw.setflags(write=False)
    mapped = load_label_mapping().remap(raw)
    np.testing.assert_array_equal(mapped, [[0, 1, 2, 255, 255]])
    assert mapped.dtype == np.uint8
    mapped[0, 1] = 0
    np.testing.assert_array_equal(raw, [[0, 14, 40, 22, 255]])


@pytest.mark.parametrize("raw", [np.array([[100]], dtype=np.uint8), np.array([[-1]]), np.array([[256]])])
def test_invalid_raw_ids_are_rejected(raw):
    with pytest.raises(ValueError, match="Unknown raw CropAndWeed IDs|byte range"):
        load_label_mapping().remap(raw)


def test_invalid_input_shapes_and_types_are_rejected():
    mapping = load_label_mapping()
    for raw in (np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2), dtype=np.float64)):
        with pytest.raises(ValueError, match="2D integer array"):
            mapping.remap(raw)


def test_fingerprint_uses_canonical_contents_and_configuration_is_validated(tmp_path):
    config = yaml.safe_load(DEFAULT_LABEL_MAPPING.read_text(encoding="utf-8"))
    path = tmp_path / "mapping.yaml"

    def write_config():
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    groups = config["target_raw_ids"]
    for ids in groups.values():
        ids.reverse()
    write_config()
    assert load_label_mapping(path).fingerprint == load_label_mapping().fingerprint

    groups[1].remove(14)
    groups[255].append(14)
    write_config()
    assert load_label_mapping(path).fingerprint != load_label_mapping().fingerprint

    groups[2].append(14)
    write_config()
    with pytest.raises(ValueError, match="appears more than once"):
        load_label_mapping(path)

    groups[255].remove(14)
    groups[2].remove(14)
    write_config()
    with pytest.raises(ValueError, match=r"Missing \[14\]"):
        load_label_mapping(path)
