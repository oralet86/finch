"""Unit tests for the N-D continuous strategy space, surrogate fits, and job planner."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from nesting import surface_space, surface_suite


def test_axis_spec_transforms_and_bounds() -> None:
    lin = surface_space.AxisSpec("a", 0.0, 10.0, "linear", lambda c, v: None)
    assert lin.from_unit(0.0) == pytest.approx(0.0)
    assert lin.from_unit(0.5) == pytest.approx(5.0)
    assert lin.from_unit(1.0) == pytest.approx(10.0)
    assert lin.to_unit(2.5) == pytest.approx(0.25)

    pw = surface_space.AxisSpec("b", 0.0, 1.0, "power2", lambda c, v: None)
    assert pw.from_unit(0.0) == pytest.approx(0.0)
    assert pw.from_unit(0.5) == pytest.approx(0.25)
    assert pw.from_unit(1.0) == pytest.approx(1.0)
    assert pw.to_unit(0.25) == pytest.approx(0.5)

    ir = surface_space.AxisSpec("k", 2.0, 6.0, "int_round", lambda c, v: None)
    assert ir.from_unit(0.0) == 2.0
    assert ir.from_unit(0.5) == 4.0
    assert ir.from_unit(1.0) == 6.0

    with pytest.raises(ValueError):
        lin.from_unit(-0.01)
    with pytest.raises(ValueError):
        lin.from_unit(1.01)


def test_continuous_space_extensibility_without_mutation() -> None:
    base = surface_space.default_surface_space()
    assert base.dim == 6
    assert base.axis_names == (
        "softness",
        "squeeze_scale",
        "leak",
        "spatial_focus",
        "jitter_ratio",
        "freeze_frac",
    )

    ext = base.extend(
        surface_space.OPTIONAL_AXES["n_pieces"],
        surface_space.OPTIONAL_AXES["ramp_steps"],
    )
    assert base.dim == 6, "extend must not mutate original space"
    assert ext.dim == 8
    assert ext.axis_names[-2:] == ("n_pieces", "ramp_steps")

    cfg = ext.to_config([0.0, 0.5, 1.0, 0.25, 0.0, 1.0, 1.0, 1.0])
    assert cfg["target_selector"]["pieces"] == 6
    assert cfg["kick_operator"]["ramp_steps"] == 6
    assert cfg["kick_controller"]["level"] == pytest.approx(0.0)
    assert cfg["soft_eval"]["pair_rule"] == {"blend": {"leak": 1.0}}
    assert cfg["weight_policy"] == {"type": "reset_each_step"}

    with pytest.raises(ValueError):
        base.extend(base.axes[0])


def test_anchor_corners_match_attribution_and_known_mechanisms() -> None:
    space = surface_space.default_surface_space()
    anchors = surface_space.default_anchors(space)
    assert set(anchors) == {
        "anchor_ghost_squeeze",
        "anchor_solid_squeeze",
        "anchor_soft_cluster",
        "anchor_center",
    }

    ghost_cfg = space.to_config(anchors["anchor_ghost_squeeze"])
    solid_cfg = space.to_config(anchors["anchor_solid_squeeze"])
    # anchor_solid_squeeze and anchor_ghost_squeeze must differ only in softness level.
    assert ghost_cfg["kick_controller"]["level"] == pytest.approx(0.0)
    assert solid_cfg["kick_controller"]["level"] == pytest.approx(1.0)
    solid_copy = copy.deepcopy(solid_cfg)
    solid_copy["kick_controller"]["level"] = 0.0
    assert solid_copy == ghost_cfg

    cluster_cfg = space.to_config(anchors["anchor_soft_cluster"])
    assert cluster_cfg["kick_controller"]["level"] == pytest.approx(0.05, abs=1e-3)
    assert cluster_cfg["kick_operator"]["squeeze_density_scale"] == pytest.approx(0.0)
    assert cluster_cfg["soft_eval"]["pair_rule"]["blend"]["leak"] == pytest.approx(0.0)
    assert cluster_cfg["target_selector"]["spatial_focus"] == pytest.approx(1.0)
    assert cluster_cfg["kick_operator"]["jitter_ratio"] == pytest.approx(0.05, abs=1e-3)
    assert cluster_cfg["kick_operator"]["freeze_frac"] == pytest.approx(0.0)

    for u in anchors.values():
        cfg = space.to_config(u)
        assert cfg["pool_policy"] == {"type": "normal_best", "stddev": 0.25}
        assert cfg["sample_budget"] == {"type": "fixed", "scale": 1.0}


def test_sobol_design_deterministic_balanced_and_space_filling() -> None:
    space = surface_space.default_surface_space()
    pts1 = space.sample_design(
        n_sobol=16, seed=42, anchors=surface_space.default_anchors(space)
    )
    pts2 = space.sample_design(
        n_sobol=16, seed=42, anchors=surface_space.default_anchors(space)
    )
    assert len(pts1) == 20
    assert [p.name for p in pts1] == [p.name for p in pts2]
    assert np.allclose([p.unit for p in pts1], [p.unit for p in pts2])

    sobol_u = np.array([p.unit for p in pts1 if p.name.startswith("sobol_")])
    assert sobol_u.shape == (16, 6)
    assert np.all(sobol_u >= 0.0) and np.all(sobol_u <= 1.0)
    assert np.all(sobol_u.min(axis=0) < 0.15)
    assert np.all(sobol_u.max(axis=0) > 0.85)


def test_response_surface_nested_loo_synergy_guards_and_null() -> None:
    space = surface_space.default_surface_space()
    pts = space.sample_design(
        n_sobol=16, seed=7, anchors=surface_space.default_anchors(space)
    )
    rng = np.random.default_rng(123)

    # Synthetic diffs vs baseline: shirts dislikes squeeze_scale; others show synergy.
    records: list[dict[str, object]] = []
    for inst in ("gardeyn4", "swim", "shirts"):
        for lay in range(1, 6):
            layout_offset = rng.normal(0.0, 0.5)
            for p in pts:
                # Response surface fits coded [-1, 1] coordinates z = 2u - 1.
                z = 2.0 * np.array(p.unit) - 1.0
                if inst == "shirts":
                    true_y = -0.15 * z[0] - 0.12 * z[1]
                else:
                    true_y = -0.35 * z[0] + 0.30 * z[1] - 0.45 * z[0] * z[1]
                obs = true_y + layout_offset + rng.normal(0.0, 0.04)
                records.append(
                    {
                        "arm": p.name,
                        "instance": inst,
                        "layout": f"{inst}-{lay}",
                        "seed": 301,
                        "diff": float(obs - layout_offset),
                    }
                )

    fit = surface_space.fit_response_surface(space, pts, records, n_boot=120, seed=0)
    assert fit["loo_r2"] > 0.60
    assert fit["main_effects"]["softness"]["coef"] < -0.15
    # Per-instance main effects must recover the negative squeeze_scale slope on shirts.
    assert fit["per_instance_main"]["shirts"]["squeeze_scale"]["coef"] < 0.0
    assert fit["per_instance_main"]["gardeyn4"]["squeeze_scale"]["coef"] > 0.0
    assert "ci_lo" in fit["per_instance_main"]["shirts"]["squeeze_scale"]
    top_pair = fit["top_interactions"][0]
    assert set(top_pair["axes"]) == {"softness", "squeeze_scale"}
    assert top_pair["coef"] < -0.10

    # Optimum must stay within Euclidean radius 0.55 of data and shirts pred >= -0.02.
    opt = surface_space.predict_surface_optimum(space, fit)
    assert opt["min_dist_to_data"] <= 0.55 + 1e-5
    assert opt["shirts_guard_satisfied"] is True
    assert opt["predicted_per_instance"]["shirts"] >= -0.02 - 1e-5
    assert opt["unit"][0] < 0.30

    # Under pure noise, leave-one-out R^2 stays low and falls back to observed_best.
    null_records = [{**r, "diff": float(rng.normal(0.0, 0.40))} for r in records]
    null_fit = surface_space.fit_response_surface(
        space, pts, null_records, n_boot=80, seed=1
    )
    assert null_fit["loo_r2"] < 0.15
    choice = surface_suite.select_stage2_candidate(space, pts, null_records, null_fit)
    assert choice["surface_signal_passed"] is False
    assert choice["source"] == "observed_best"


def test_surface_suite_job_counts_and_wave_exact_8h_budget(
    bank: dict[tuple[str, int], Path], tmp_path: Path
) -> None:
    space = surface_space.default_surface_space()
    pts = space.sample_design(
        n_sobol=surface_suite.N_SOBOL,
        seed=surface_suite.SOBOL_SEED,
        anchors=surface_space.default_anchors(space),
    )
    s1_jobs = surface_suite.stage1_jobs(
        Path("sparrow-strategy"),
        bank,
        space,
        pts,
        tmp_path / "s1_cfgs",
    )
    # 20 continuous points + baseline swap = 21 arms x 3 inst x 5 bank layouts x 1 seed.
    assert len(s1_jobs) == 21 * 3 * 5 * 1
    assert len({j.key for j in s1_jobs}) == len(s1_jobs)
    s2_early = surface_suite.stage2_jobs(
        Path("sparrow-strategy"),
        bank,
        "surface_opt",
        space.to_config([0.0] * 6),
        tmp_path / "s2_early_cfgs",
        surface_suite.CONFIRM_EARLY_SEEDS,
        "s2e",
    )
    s2_late = surface_suite.stage2_jobs(
        Path("sparrow-strategy"),
        bank,
        "surface_opt",
        space.to_config([0.0] * 6),
        tmp_path / "s2_late_cfgs",
        surface_suite.CONFIRM_LATE_SEEDS,
        "s2l",
    )
    # 2 arms (swap + winner) x 3 instances x 5 bank layouts x 4 early / 2 late seeds.
    assert len(s2_early) == 2 * 3 * 5 * 4
    assert len(s2_late) == 2 * 3 * 5 * 2

    # Combined wall time across gate (4 waves x 62 s), Stage 1, and Stage 2 <= 7.8 h.
    h_gate = 4 * 62 / 3600.0
    h_s1 = surface_suite.estimate_wave_hours(s1_jobs, batch_key="layout_seed")
    h_s2e = surface_suite.estimate_wave_hours(s2_early, batch_key="seed")
    h_s2l = surface_suite.estimate_wave_hours(s2_late, batch_key="seed")
    total_h = h_gate + h_s1 + h_s2e + h_s2l
    assert 6.5 <= total_h <= 7.80, (
        f"wave-exact budget must leave safety buffer under 8h, got {total_h:.2f}h"
    )
