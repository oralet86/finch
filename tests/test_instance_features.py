"""Unit tests for static problem-geometry and placed-solution feature extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from nesting import instance_features


def test_extract_core_instances_valid_ranges() -> None:
    feats = instance_features.extract_all_instances()
    assert len(feats) >= 20
    # Area-weighted (_w) shape ratios lie in [0, 1] except elongation_w >= 1.
    for name in ("gardeyn4", "swim", "shirts"):
        f = feats[name]
        assert 0.0 <= f["concavity_area_w"] <= 1.0
        assert 0.0 <= f["rectangularity_w"] <= 1.0
        assert 0.0 <= f["rectilinearity_w"] <= 1.0
        assert 0.0 <= f["max_group_count_share"] <= 1.0
        assert f["elongation_w"] >= 1.0
    # Benchmark gardeyn4 has 80 pieces with a largest identical-piece group of 20 (25%).
    assert feats["gardeyn4"]["n_items"] == 80.0
    assert abs(feats["gardeyn4"]["max_group_count_share"] - (20.0 / 80.0)) < 1e-9
    # Only gardeyn4 allows 90-degree rotations; swim and shirts allow only 0/180 deg.
    assert feats["gardeyn4"]["rot_has_90deg"] == 1.0
    assert feats["swim"]["rot_has_90deg"] == 0.0
    assert feats["shirts"]["rot_has_90deg"] == 0.0


def test_extract_layout_features_on_bank() -> None:
    sol = Path(
        "runs/nesting-gap/layout-bank/gardeyn4-s1-t120/output/final_gardeyn4.json"
    )
    if not sol.exists():
        pytest.skip(f"saved warm-start solution not present: {sol}")
    lf = instance_features.extract_layout_features(sol)
    # Typical 120 s gardeyn4 solution density sits between 70% and 85%.
    assert 0.70 < lf["start_density"] < 0.85
    assert abs((lf["start_density"] + lf["headroom_1_minus_d"]) - 1.0) < 1e-9
    assert lf["x_fill_std"] >= 0.0
    assert lf["bbox_overlap_pairs_per_item"] >= 0.0
