"""Unit tests for the multi-instance 6D design, feature selector, and Stage 2 stats."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from nesting import feature_map_suite, geometry, instance_features, surface_space


def test_res4_design_orthogonality_and_core_axes_mapping() -> None:
    pts = feature_map_suite.build_stage1_design()
    names = [p.name for p in pts]
    assert len(pts) == 18
    assert "sobol_06" in names
    assert "anchor_center" in names
    res4 = [p for p in pts if p.name.startswith("res4_")]
    assert len(res4) == 16

    space = surface_space.default_surface_space()
    assert space.axis_names == (
        "softness",
        "squeeze_scale",
        "leak",
        "spatial_focus",
        "jitter_ratio",
        "freeze_frac",
    )

    u_mat = np.asarray([p.unit for p in res4], dtype=float)
    assert np.all((np.isclose(u_mat, 0.15)) | (np.isclose(u_mat, 0.85)))

    # Map {0.15, 0.85} to {-0.70, +0.70} and check col 2 = c0*c1*c5, col 3 = c1*c5*c4.
    z_mat = 2.0 * u_mat - 1.0
    signs = np.sign(z_mat)
    assert np.allclose(signs[:, 2], signs[:, 0] * signs[:, 1] * signs[:, 5])
    assert np.allclose(signs[:, 3], signs[:, 1] * signs[:, 5] * signs[:, 4])

    # Condition number 1.0 confirms equal column norms and exact orthogonality of z_mat.
    assert np.isclose(np.linalg.cond(z_mat), 1.0, atol=1e-10)
    all_pairs = np.column_stack(
        [z_mat[:, i] * z_mat[:, j] for i, j in itertools.combinations(range(6), 2)]
    )
    assert float(np.max(np.abs(z_mat.T @ all_pairs))) < 1e-12

    # The 7 two-factor alias blocks must be mutually orthogonal and orthogonal to z_mat.
    blocks = feature_map_suite.res4_pairwise_block_matrix(z_mat)
    assert blocks.shape == (16, 7)
    assert np.isclose(np.linalg.cond(blocks), 1.0, atol=1e-10)
    assert float(np.max(np.abs(z_mat.T @ blocks))) < 1e-12


def test_instance_and_seed_splits_disjoint_and_decorrelated() -> None:
    s1 = feature_map_suite.STAGE1_INSTANCES
    s2 = feature_map_suite.STAGE2_INSTANCES
    assert len(s1) == 10
    assert len(s2) == 4
    assert set(s1).isdisjoint(set(s2))

    assert set(feature_map_suite.TRIAL_SEEDS).isdisjoint(feature_map_suite.STAGE1_SEEDS)
    assert set(feature_map_suite.TRIAL_SEEDS).isdisjoint(feature_map_suite.STAGE2_SEEDS)
    assert set(feature_map_suite.STAGE1_SEEDS).isdisjoint(
        feature_map_suite.STAGE2_SEEDS
    )

    feats = instance_features.extract_all_instances()
    sel = feature_map_suite.SELECTOR_FEATURES
    assert len(sel) == 6
    mat = np.asarray([[feats[inst][f] for f in sel] for inst in s1], dtype=float)
    corr = np.corrcoef(mat.T)
    max_off = float(np.max(np.abs(corr - np.eye(len(sel)))))
    assert max_off < 0.62


def test_job_ordering_seed_outermost_and_stage2_latin_square(tmp_path: Path) -> None:
    dummy_cfg = tmp_path / "cfg.json"
    dummy_cfg.write_text("{}\n", encoding="utf-8")

    # Stage 1: 10 instances x (18 design points + swap = 19 arms) x 3 seeds = 570 jobs.
    s1_cfgs = {p.name: dummy_cfg for p in feature_map_suite.build_stage1_design()}
    s1_jobs = feature_map_suite.stage1_jobs(
        default_swap_cfg=dummy_cfg,
        arm_cfgs=s1_cfgs,
        instances=feature_map_suite.STAGE1_INSTANCES,
        seeds=feature_map_suite.STAGE1_SEEDS,
    )
    assert len(s1_jobs) == 10 * 19 * 3
    seen_seeds = [j.seed for j in s1_jobs]
    assert seen_seeds == sorted(seen_seeds)

    # Stage 2: 4 held-out instances x 4 arms x 8 seeds so each arm runs 2x per slot.
    arm_cfgs_by_inst = {
        inst: {
            "swap": dummy_cfg,
            "sobol_06": dummy_cfg,
            "universal_best": dummy_cfg,
            "feature_selected": dummy_cfg,
        }
        for inst in feature_map_suite.STAGE2_INSTANCES
    }
    s2_jobs = feature_map_suite.stage2_jobs(
        arm_cfgs_by_inst=arm_cfgs_by_inst,
        instances=feature_map_suite.STAGE2_INSTANCES,
        seeds=feature_map_suite.STAGE2_SEEDS,
    )
    assert len(s2_jobs) == 4 * 4 * 8
    assert [j.seed for j in s2_jobs] == sorted(j.seed for j in s2_jobs)

    # Check every 4-job parallel wave pairs all 4 arms on the same (instance, seed).
    slot_counts: dict[str, Counter[tuple[str, int]]] = {
        inst: Counter() for inst in feature_map_suite.STAGE2_INSTANCES
    }
    for w_start in range(0, len(s2_jobs), 4):
        wave = s2_jobs[w_start : w_start + 4]
        insts = {dict(j.extra)["instance"] for j in wave}
        seeds = {j.seed for j in wave}
        arms = {dict(j.extra)["arm"] for j in wave}
        assert len(insts) == 1
        assert len(seeds) == 1
        assert arms == {"swap", "sobol_06", "universal_best", "feature_selected"}
        inst = str(next(iter(insts)))
        for slot, job in enumerate(wave):
            slot_counts[inst][(str(dict(job.extra)["arm"]), slot)] += 1

    for inst in feature_map_suite.STAGE2_INSTANCES:
        for arm in ("swap", "sobol_06", "universal_best", "feature_selected"):
            for slot in range(4):
                assert slot_counts[inst][(arm, slot)] == 2


def test_feature_selector_interior_capable_and_clips_extrapolation() -> None:
    pts = feature_map_suite.build_stage1_design()
    rng = np.random.default_rng(7)
    insts = list(feature_map_suite.STAGE1_INSTANCES)
    feats = instance_features.extract_all_instances()

    # Synthetic concave dome (gamma_rad = -0.50) driven by concavity and homogeneity.
    x_raw = {
        i: {f: feats[i][f] for f in feature_map_suite.SELECTOR_FEATURES} for i in insts
    }
    conc_vals = np.array([x_raw[i]["concavity_area_w"] for i in insts])
    conc_z = (conc_vals - conc_vals.mean()) / conc_vals.std()
    hom_vals = np.array([x_raw[i]["max_group_count_share"] for i in insts])
    hom_z = (hom_vals - hom_vals.mean()) / hom_vals.std()

    # Build uncentered arm densities (arbitrary 75-85% base) to test centering logic.
    arm_means: dict[str, dict[str, float]] = {}
    for idx, inst in enumerate(insts):
        # Slopes on axis 1 (squeeze_scale) and axis 5 (freeze_frac) depend on features.
        true_s = np.array([0.05, 0.25 * conc_z[idx], 0.0, 0.0, 0.0, -0.22 * hom_z[idx]])
        base_level = 75.0 + 10.0 * rng.random()
        arm_means[inst] = {}
        for p in pts:
            z = 2.0 * np.asarray(p.unit, dtype=float) - 1.0
            y = (
                base_level
                + float(true_s @ z)
                - 0.50 * float(np.sum(z * z))
                + float(rng.normal(0.0, 0.015))
            )
            arm_means[inst][p.name] = y

    fit = feature_map_suite.fit_feature_selector(
        instances=insts,
        instance_feature_map=x_raw,
        arm_means=arm_means,
        design_points=pts,
    )
    assert fit["gamma_rad"] < -0.3
    assert fit["loio_cv"]["adaptive_r2"] > 0.35
    assert fit["loio_cv"]["adaptive_r2"] > fit["loio_cv"]["intercept_only_r2"]

    # Predictions for an interior-feature problem must lie strictly inside [0.15, 0.85].
    u_pred = feature_map_suite.predict_unit(fit, x_raw["swim"])
    assert len(u_pred) == 6
    assert all(0.15 <= u <= 0.85 for u in u_pred)
    assert any(0.20 < u < 0.80 for u in u_pred)

    # Inference clips unseen features to +/-2 SD, so +10 SD must match +2 SD exactly.
    extreme_hi = {
        f: float(fit["feature_mean"][f]) + 10.0 * float(fit["feature_sd"][f])
        for f in feature_map_suite.SELECTOR_FEATURES
    }
    clip_hi = {
        f: float(fit["feature_mean"][f]) + 2.0 * float(fit["feature_sd"][f])
        for f in feature_map_suite.SELECTOR_FEATURES
    }
    u_ext = feature_map_suite.predict_unit(fit, extreme_hi)
    u_clp = feature_map_suite.predict_unit(fit, clip_hi)
    assert np.allclose(u_ext, u_clp, atol=1e-9)

    # Under positive curvature, the slope floor keeps tiny noisy slopes near 0.5.
    u_weak = feature_map_suite.slopes_to_unit(
        np.array([0.01, -0.02, 0.0, 0.01, -0.01, 0.02]), gamma_rad=0.05
    )
    assert all(0.40 < u < 0.60 for u in u_weak)


def test_bh_fdr_drops_zero_variance_and_checks_leverage() -> None:
    insts = list(feature_map_suite.STAGE1_INSTANCES)
    feats = instance_features.extract_all_instances()
    # Synthetic slopes correlated with concavity_area_w on squeeze_scale.
    slopes = {
        inst: {
            "softness": 0.01 * idx,
            "squeeze_scale": 0.8 * feats[inst]["concavity_area_w"] - 0.1,
            "leak": 0.0,
            "spatial_focus": 0.0,
            "jitter_ratio": 0.0,
            "freeze_frac": -0.5 * feats[inst]["max_group_count_share"],
        }
        for idx, inst in enumerate(insts)
    }
    blocks = {
        inst: {b: 0.01 * (i + idx) for i, b in enumerate(feature_map_suite.BLOCK_NAMES)}
        for idx, inst in enumerate(insts)
    }
    corr_res = feature_map_suite.compute_feature_correlations(
        instances=insts,
        all_features=feats,
        main_slopes=slopes,
        block_slopes=blocks,
    )
    assert "rot_is_continuous" in corr_res["dropped_constant_features"]
    assert len(corr_res["confirmatory_36"]) == 36
    # Verify exact correlation passes Benjamini-Hochberg false-discovery-rate control.
    hit = next(
        r
        for r in corr_res["confirmatory_36"]
        if r["feature"] == "concavity_area_w" and r["term"] == "squeeze_scale"
    )
    assert hit["pearson_r"] > 0.999
    assert hit["fdr_q"] < 0.001
    assert 0.0 <= hit["max_loo_delta_r"] <= 2.0


def test_stage2_stratified_stats_and_decision_rules_exhaustive() -> None:
    # Within-instance differences are constant (+0.5, +0.3, +0.2, +0.1; mean 0.275).
    arm_by_inst = {
        "gardeyn5": [70.5] * 8,
        "shapes1": [77.5] * 8,
        "gardeyn8": [90.5] * 8,
        "trousers": [92.5] * 8,
    }
    ctrl_by_inst = {
        "gardeyn5": [70.0] * 8,
        "shapes1": [77.2] * 8,
        "gardeyn8": [90.3] * 8,
        "trousers": [92.4] * 8,
    }
    st = feature_map_suite.stratified_paired_summary(arm_by_inst, ctrl_by_inst)
    assert np.isclose(st["pooled_mean_diff"], 0.275, atol=1e-9)
    # Stratified SE reflects zero within-instance variance; instance SE sees spread.
    assert st["strat_se"] < 1e-9
    assert st["instance_mean_se"] > 0.0

    # Fixed 6D arm beats swap while feature_selected loses to it -> Outcome B.
    def make_sum(m: float, lo: float, hi: float) -> dict[str, float]:
        return {"pooled_mean_diff": m, "strat_ci_low": lo, "strat_ci_high": hi}

    verdict_b = feature_map_suite.classify_stage2_outcome(
        fs_vs_swap=make_sum(0.10, -0.05, 0.25),
        s06_vs_swap=make_sum(0.40, 0.20, 0.60),
        univ_vs_swap=make_sum(0.25, 0.05, 0.45),
        fs_vs_best_fixed=make_sum(-0.30, -0.50, -0.10),
        per_inst_fs_vs_best_fixed={
            "gardeyn5": -0.3,
            "shapes1": -0.3,
            "gardeyn8": -0.3,
            "trousers": -0.3,
        },
        stage1_loio_beats_intercept=False,
    )
    assert verdict_b == "Outcome B"

    # Feature-selected arm beats swap and the better fixed 6D arm -> Outcome A.
    verdict_a = feature_map_suite.classify_stage2_outcome(
        fs_vs_swap=make_sum(0.45, 0.25, 0.65),
        s06_vs_swap=make_sum(0.25, 0.05, 0.45),
        univ_vs_swap=make_sum(0.20, 0.01, 0.39),
        fs_vs_best_fixed=make_sum(0.20, 0.04, 0.36),
        per_inst_fs_vs_best_fixed={
            "gardeyn5": 0.3,
            "shapes1": 0.2,
            "gardeyn8": 0.15,
            "trousers": 0.15,
        },
        stage1_loio_beats_intercept=True,
    )
    assert verdict_a == "Outcome A"

    # No 6D arm reliably beats swap -> Outcome C.
    verdict_c = feature_map_suite.classify_stage2_outcome(
        fs_vs_swap=make_sum(0.05, -0.15, 0.25),
        s06_vs_swap=make_sum(0.08, -0.10, 0.26),
        univ_vs_swap=make_sum(0.02, -0.18, 0.22),
        fs_vs_best_fixed=make_sum(-0.03, -0.20, 0.14),
        per_inst_fs_vs_best_fixed={
            "gardeyn5": 0.0,
            "shapes1": -0.05,
            "gardeyn8": -0.02,
            "trousers": -0.05,
        },
        stage1_loio_beats_intercept=False,
    )
    assert verdict_c == "Outcome C"


def test_feature_selector_does_not_overfit_pure_noise() -> None:
    pts = feature_map_suite.build_stage1_design()
    insts = list(feature_map_suite.STAGE1_INSTANCES)
    feats = instance_features.extract_all_instances()
    rng = np.random.default_rng(2026)

    # Pure noise: zero true feature-slope relationship across 10 instances.
    r2_vals = []
    for _ in range(10):
        arm_means = {
            inst: {p.name: 80.0 + float(rng.normal(0.0, 0.4)) for p in pts}
            for inst in insts
        }
        fit = feature_map_suite.fit_feature_selector(
            instances=insts,
            instance_feature_map=feats,
            arm_means=arm_means,
            design_points=pts,
        )
        r2_vals.append(float(fit["loio_cv"]["adaptive_r2"]))
    # Under pure noise, leave-one-instance-out CV R^2 must average <= 0.05.
    assert float(np.mean(r2_vals)) <= 0.05


def test_overlap_share_handles_f32_self_touching_polygon(tmp_path: Path) -> None:
    # A tiny self-touching vertex perturbation must be repaired rather than raising.
    sol = {
        "name": "tiny_self_touch",
        "strip_height": 10.0,
        "items": [
            {
                "id": 0,
                "shape": {
                    "type": "simple_polygon",
                    "data": [
                        [0.0, 0.0],
                        [4.0, 0.0],
                        [4.0, 4.0],
                        [2.0, 4.0],
                        [2.0 + 1e-12, 4.0 + 1e-12],
                        [2.0, 4.0 - 1e-12],
                        [0.0, 4.0],
                    ],
                },
            }
        ],
        "solution": {
            "strip_width": 10.0,
            "density": 0.16,
            "layout": {
                "placed_items": [
                    {
                        "item_id": 0,
                        "transformation": {"rotation": 0.0, "translation": [1.0, 1.0]},
                    }
                ]
            },
        },
    }
    sol_path = tmp_path / "sol.json"
    sol_path.write_text(json.dumps(sol), encoding="utf-8")
    ov = geometry.overlap_share(sol_path)
    assert abs(ov) < 1e-9
