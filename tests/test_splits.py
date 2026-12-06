"""Check grouped split leakage constraints and frozen-manifest provenance."""

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from src.data.label_mapping import load_label_mapping
from src.data.splits import create_splits, load_split_manifest, validate_split_rows


def _fixture(tmp_path: Path, *, annotations: bool = False) -> tuple[Path, Path, list[str]]:
    source = tmp_path / "raw"
    source.mkdir()
    inventory = tmp_path / "inventory"
    inventory.mkdir()
    inventory_rows = []
    for session in range(60):
        prefix, subset = ("ave", "Application") if session % 2 else ("vwg", "Experimental")
        for index in range(1, 1 + (session % 3 + 1)):
            stem = f"{prefix}-{session:04d}-{index:04d}"
            raw = {0: 100 - int(session % 2 == 0) - int(session % 3 == 0)}
            if session % 2 == 0:
                raw[1] = 1
            if session % 3 == 0:
                raw[29] = 1
            inventory_rows.append({
                "image_id": stem, "session_id": stem[:8], "subset": subset,
                "image_path": "" if annotations else f"images/{stem}.jpg",
                "mask_path": f"labelIds/CropAndWeed/{stem}.png", "boxes_path": f"bboxes/{stem}.csv",
                "params_path": f"params/{stem}.csv", "usable_semantic": str(not annotations),
                "mask_width": 10, "mask_height": 10, "raw_id_counts": json.dumps(raw),
                "moisture": session % 3, "soil": 1, "lighting": session % 2, "separability": session % 3,
            })
    with (inventory / "inventory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(inventory_rows[0]))
        writer.writeheader()
        writer.writerows(inventory_rows)
    (inventory / "inventory_summary.json").write_text(json.dumps({
        "scope": "annotations" if annotations else "release", "dataset_root": str(source),
        "sample_records": len(inventory_rows), "usable_semantic_pairs": 0 if annotations else len(inventory_rows),
        "expected_release_counts": {"images": len(inventory_rows), "sessions": 60},
        "release_manifest": {"scope": "annotations-only" if annotations else "full", "release_fingerprint": "a" * 64},
    }), encoding="utf-8")
    image_ids = [row["image_id"] for row in inventory_rows]
    hash_path = tmp_path / "image_fingerprints.csv"
    entries = [f"{stem},{hashlib.sha256(stem.encode()).hexdigest()}" for stem in image_ids]
    entries[1] = f"{image_ids[1]},{hashlib.sha256(image_ids[0].encode()).hexdigest()}"
    hash_path.write_text("image_id,file_sha256\n" + "\n".join(entries) + "\n", encoding="utf-8")
    return inventory, hash_path, image_ids


def _run(inventory: Path, output: Path, **kwargs: object) -> dict:
    mapping = load_label_mapping()
    return create_splits(inventory, output, mapping.targets, mapping_version=mapping.version,
                         mapping_fingerprint=mapping.fingerprint, **kwargs)


def test_frozen_split_groups_sites_and_duplicate_sessions_transitively(tmp_path: Path) -> None:
    inventory, hashes, ids = _fixture(tmp_path)
    site_map = tmp_path / "sites.csv"
    site_map.write_text(f"session_id,site_id\n{ids[1][:8]},site-1\n{ids[3][:8]},site-1\n", encoding="utf-8")
    pairs = tmp_path / "confirmed.csv"
    pairs.write_text(f"image_id_a,image_id_b\n{ids[3]},{ids[6]}\n", encoding="utf-8")
    output = tmp_path / "v1"
    summary = _run(inventory, output, image_hashes_path=hashes, site_map_path=site_map, confirmed_duplicates_path=pairs)
    rows = {row.image_id: row for row in load_split_manifest(output / "split_manifest.csv")}
    assert len(rows) == len(ids)
    assert len({rows[ids[index]].group_id for index in (0, 1, 3, 6)}) == 1
    assert len({rows[ids[index]].split for index in (0, 1, 3, 6)}) == 1
    assert summary["grouping"]["cross_session_sha256_groups"] == 1
    assert summary["grouping"]["confirmed_duplicate_pairs"] == 1
    for stats in summary["splits"].values():
        assert abs(stats["image_fraction"] - stats["target_fraction"]) <= 0.04
        assert min(stats["coverage"]["pixels"].values()) > 0


def test_planning_manifest_is_reproducible_and_rejected_as_frozen(tmp_path: Path) -> None:
    inventory, _, ids = _fixture(tmp_path, annotations=True)
    output = tmp_path / "plan"
    with pytest.raises(ValueError, match="full release-scope"):
        _run(inventory, output)
    first = _run(inventory, output, planning=True)
    original = (output / "split_manifest.csv").read_bytes()
    assert _run(inventory, output, planning=True) == first
    assert (output / "split_manifest.csv").read_bytes() == original
    with pytest.raises(ValueError, match="different contents"):
        _run(inventory, output, planning=True, seed=781)
    with pytest.raises(ValueError, match="Planning manifest"):
        load_split_manifest(output / "split_manifest.csv")
    rows = load_split_manifest(output / "split_manifest.csv", require_frozen=False)
    assert len(rows) == len(ids) and all(not row.image_path for row in rows)


def test_rejects_partial_rgb_evidence_and_detects_tampered_split(tmp_path: Path) -> None:
    inventory, hashes, _ = _fixture(tmp_path)
    partial = tmp_path / "partial.csv"
    partial.write_text("\n".join(hashes.read_text(encoding="utf-8").splitlines()[:-1]), encoding="utf-8")
    output = tmp_path / "v1"
    with pytest.raises(ValueError, match="coverage is incomplete"):
        _run(inventory, output, image_hashes_path=partial)
    assert not output.exists()
    _run(inventory, output, image_hashes_path=hashes)
    path = output / "split_manifest.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_split_manifest(path)


@pytest.mark.parametrize("identity", ["session_id", "site_id", "group_id"])
def test_manifest_rejects_cross_split_group_leakage(tmp_path: Path, identity: str) -> None:
    inventory, hashes, _ = _fixture(tmp_path)
    output = tmp_path / "v1"
    _run(inventory, output, image_hashes_path=hashes)
    rows = list(load_split_manifest(output / "split_manifest.csv"))
    if identity == "session_id":
        matching = next(row for row in rows if row.image_id != rows[0].image_id and row.session_id == rows[0].session_id)
        rows[rows.index(matching)] = replace(matching, split="test")
    else:
        first = rows[0]
        last = rows[-1]
        value = getattr(first, identity) or "verified-site"
        rows[0] = replace(first, **{identity: value})
        rows[-1] = replace(last, **{identity: value})
    with pytest.raises(ValueError, match=f"leakage across {identity}"):
        validate_split_rows(rows)
