"""Map Sparrow's 6D perturbation space across problems and fit a feature selector.

Every run starts from scratch (cold start) using a 6-parameter soft-perturbation
config defined in ``surface_space``. Stage 1 evaluates a 16-point
fractional-factorial design plus two reference configs across 10 benchmark
problems, tests correlations with static problem features (Benjamini-Hochberg FDR),
and fits a regularized linear model (leave-one-instance-out RidgeCV) mapping a
problem's geometry to a 6D config. Stage 2 compares that adaptive selector against
baseline ``swap`` and two fixed configs on 4 unseen problems.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from scipy.stats import t as student_t
from sklearn.linear_model import RidgeCV

from . import (
    cold_benchmark,
    geometry,
    instance_features,
    logs,
    runner,
    strategy_suite,
    surface_space,
)

logger = logging.getLogger(__name__)

STRATEGY_BINARY = runner.STRATEGY_BINARY
OUTPUT_DIR = runner.REPOSITORY_ROOT / "runs" / "exp-featuremap1"

STAGE1_INSTANCES: tuple[str, ...] = (
    "gardeyn4",
    "swim",
    "shirts",
    "blaz1",
    "dagli",
    "gardeyn2",
    "gardeyn7",
    "gardeyn9",
    "jakobs2",
    "mao",
)
STAGE2_INSTANCES: tuple[str, ...] = (
    "gardeyn5",
    "shapes1",
    "gardeyn8",
    "trousers",
)
SELECTOR_FEATURES: tuple[str, ...] = (
    "concavity_area_w",
    "max_group_count_share",
    "area_gini",
    "rectilinearity_w",
    "rot_has_90deg",
    "max_diam_rel_h",
)

# Disjoint seed blocks per phase and explore/compress time budgets in seconds.
TRIAL_SEEDS: tuple[int, ...] = (911, 912)
STAGE1_SEEDS: tuple[int, ...] = (501, 502, 503)
STAGE2_SEEDS: tuple[int, ...] = (601, 602, 603, 604, 605, 606, 607, 608)

STAGE1_EXPLORE = 72
STAGE1_COMPRESS = 18
STAGE2_EXPLORE = 144
STAGE2_COMPRESS = 36
STAGE2_READS: tuple[int, ...] = (72, 144)

# Interior box u in [0.15, 0.85] corresponding to coded z = 2u - 1 in [-0.70, 0.70].
TRUST_LOW = 0.15
TRUST_HIGH = 0.85
Z_BOUND = 0.70
FLAT_SLOPE_FLOOR = 0.15
RIDGE_ALPHAS: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

# Fixed reference 6D unit point in surface_space order (outside the interior box).
SOBOL_06_UNIT: tuple[float, ...] = (
    0.876506794244051,
    0.5711799087002873,
    0.37242960184812546,
    0.427827431820333,
    0.12007075548171997,
    0.32039522007107735,
)

# 7 orthogonal 2-factor alias blocks for 2^(6-2) with E=ABC (idx 2) and F=BCD (idx 3).
BLOCK_SPECS: tuple[tuple[str, int, int], ...] = (
    ("B1:soft*sqz+frz*leak", 0, 1),
    ("B2:soft*frz+sqz*leak", 0, 5),
    ("B3:soft*jit+leak*foc", 0, 4),
    ("B4:soft*foc+jit*leak", 0, 3),
    ("B5:sqz*frz+soft*leak+jit*foc", 1, 5),
    ("B6:sqz*jit+frz*foc", 1, 4),
    ("B7:frz*jit+sqz*foc", 5, 4),
)
BLOCK_NAMES: tuple[str, ...] = tuple(spec[0] for spec in BLOCK_SPECS)

STAGE2_ARMS: tuple[str, ...] = (
    "swap",
    "sobol_06",
    "universal_best",
    "feature_selected",
)


def build_stage1_design(
    space: surface_space.ContinuousSpace | None = None,
) -> list[surface_space.DesignPoint]:
    """Build the 18 continuous Stage 1 configs in ``surface_space`` axis order.

    Includes ``sobol_06`` (a fixed reference point), ``anchor_center`` at ``(0.5)^6``
    for estimating radial curvature, and 16 Resolution-IV ``2^(6-2)`` interior points
    at ``u in {0.15, 0.85}`` where main effects are unaliased with all 2-factor pairs.
    """
    sp = surface_space.default_surface_space() if space is None else space
    pts: list[surface_space.DesignPoint] = [
        surface_space.DesignPoint(
            name="sobol_06",
            unit=SOBOL_06_UNIT,
            physical=sp.to_physical(SOBOL_06_UNIT),
            kind="anchor",
        ),
        surface_space.DesignPoint(
            name="anchor_center",
            unit=(0.5,) * sp.dim,
            physical=sp.to_physical((0.5,) * sp.dim),
            kind="anchor",
        ),
    ]
    for k in range(16):
        a = 1.0 if ((k >> 0) & 1) else -1.0  # softness (idx 0)
        b = 1.0 if ((k >> 1) & 1) else -1.0  # squeeze_scale (idx 1)
        c = 1.0 if ((k >> 2) & 1) else -1.0  # freeze_frac (idx 5)
        d = 1.0 if ((k >> 3) & 1) else -1.0  # jitter_ratio (idx 4)
        e = a * b * c  # leak (idx 2)
        f = b * c * d  # spatial_focus (idx 3)
        # Reorder (a, b, c, d, e, f) into surface_space's 6 core axis positions.
        signs_core = (a, b, e, f, d, c)
        unit = tuple(0.5 + 0.5 * Z_BOUND * s for s in signs_core)
        pts.append(
            surface_space.DesignPoint(
                name=f"res4_{k:02d}",
                unit=unit,
                physical=sp.to_physical(unit),
                # DesignPoint.kind only accepts "anchor" or "sobol".
                kind="sobol",
            )
        )
    return pts


def res4_pairwise_block_matrix(z_mat: np.ndarray) -> np.ndarray:
    """Return the (N, 7) matrix of 2-factor product columns on coded ``z``."""
    cols = [z_mat[:, i] * z_mat[:, j] for _, i, j in BLOCK_SPECS]
    return np.column_stack(cols)


def _write_arm_configs(
    cfg_dir: Path,
    space: surface_space.ContinuousSpace,
    points: Sequence[surface_space.DesignPoint],
) -> tuple[Path, dict[str, Path]]:
    default_swap = runner.write_json_config(
        cfg_dir / "default_swap.json", strategy_suite.default_strategy_config()
    )
    arm_cfgs = runner.write_configs(
        cfg_dir, {pt.name: space.to_config(pt.unit) for pt in points}
    )
    return default_swap, arm_cfgs


def stage1_jobs(
    *,
    default_swap_cfg: Path,
    arm_cfgs: Mapping[str, Path],
    instances: Sequence[str] = STAGE1_INSTANCES,
    seeds: Sequence[int] = STAGE1_SEEDS,
    explore: int = STAGE1_EXPLORE,
    compress: int = STAGE1_COMPRESS,
    prefix: str = "fmap1-s1",
) -> list[runner.Job]:
    """Build seed-outermost Stage 1 cold-start jobs with rotated arm order per seed.

    Rotating the arm order balances CPU-slot and deadline-truncation effects across
    arms.
    """
    arm_names = ["swap", *sorted(arm_cfgs.keys())]
    jobs: list[runner.Job] = []
    for s_idx, seed in enumerate(seeds):
        for i_idx, inst in enumerate(instances):
            source = runner.instance_path(inst)
            shift = (s_idx + i_idx) % len(arm_names)
            ordered = arm_names[shift:] + arm_names[:shift]
            for arm in ordered:
                cfg_path = default_swap_cfg if arm == "swap" else arm_cfgs[arm]
                jobs.append(
                    runner.Job(
                        key=f"{prefix}-{inst}-s{seed}-{arm}",
                        input_path=source,
                        seed=seed,
                        explore=explore,
                        compress=compress,
                        binary=STRATEGY_BINARY,
                        extra=(("instance", inst), ("arm", arm)),
                        flags=("--strategy-config", str(cfg_path.resolve())),
                    )
                )
    return jobs


def stage2_jobs(
    *,
    arm_cfgs_by_inst: Mapping[str, Mapping[str, Path]],
    instances: Sequence[str] = STAGE2_INSTANCES,
    seeds: Sequence[int] = STAGE2_SEEDS,
    explore: int = STAGE2_EXPLORE,
    compress: int = STAGE2_COMPRESS,
    prefix: str = "fmap1-s2",
) -> list[runner.Job]:
    """Build seed-outermost Stage 2 jobs cycling the 4 arms across 4-seed Latin waves.

    Each 4-seed cycle places every arm once in each of the 4 parallel CPU slots.
    """
    jobs: list[runner.Job] = []
    for s_idx, seed in enumerate(seeds):
        shift = s_idx % len(STAGE2_ARMS)
        wave_arms = STAGE2_ARMS[shift:] + STAGE2_ARMS[:shift]
        for inst in instances:
            source = runner.instance_path(inst)
            cfgs = arm_cfgs_by_inst[inst]
            for arm in wave_arms:
                jobs.append(
                    runner.Job(
                        key=f"{prefix}-{inst}-s{seed}-{arm}",
                        input_path=source,
                        seed=seed,
                        explore=explore,
                        compress=compress,
                        binary=STRATEGY_BINARY,
                        extra=(("instance", inst), ("arm", arm)),
                        flags=("--strategy-config", str(cfgs[arm].resolve())),
                    )
                )
    return jobs


def slopes_to_unit(
    slopes: np.ndarray,
    *,
    gamma_rad: float,
    z_bound: float = Z_BOUND,
    flat_floor: float = FLAT_SLOPE_FLOOR,
) -> tuple[float, ...]:
    """Map predicted 6D density slopes into ``[TRUST_LOW, TRUST_HIGH]^6``.

    Assumes an isotropic quadratic surrogate ``y(z) = c + s^T z + gamma_rad * ||z||^2``
    to maximize density: when ``gamma_rad < -1e-4`` (concave interior dome), uses the
    analytic peak ``z* = -s / (2 * gamma_rad)``; otherwise takes a soft-normalized step
    using ``flat_floor`` so noisy near-zero slopes remain near ``0.5``.
    """
    s = np.asarray(slopes, dtype=float)
    if gamma_rad < -1e-4:
        z_star = np.clip(-s / (2.0 * gamma_rad), -z_bound, z_bound)
    else:
        scale = max(float(np.max(np.abs(s))), flat_floor)
        z_star = np.clip(z_bound * s / scale, -z_bound, z_bound)
    u = 0.5 * (1.0 + z_star)
    return tuple(float(np.clip(v, TRUST_LOW, TRUST_HIGH)) for v in u)


def _standardize_and_clip_train(
    x_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(x_train, axis=0)
    sd = np.std(x_train, axis=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    x_std = (x_train - mean) / sd_safe
    # Training features stay unclipped; lo_clip/hi_clip clamp unseen test inputs only.
    lo_clip = np.maximum(-2.0, np.min(x_std, axis=0))
    hi_clip = np.minimum(2.0, np.max(x_std, axis=0))
    return x_std, mean, sd_safe, lo_clip, hi_clip


def _estimate_instance_slopes_and_rad(
    instances: Sequence[str],
    arm_means: Mapping[str, Mapping[str, float]],
    design_points: Sequence[surface_space.DesignPoint],
) -> tuple[np.ndarray, np.ndarray, float, dict[str, dict[str, float]]]:
    """Compute centered means, orthogonal 6D main/block slopes, and radial curvature.

    Fits per-instance slopes from the 16 orthogonal Resolution-IV points, then
    regresses the linear-tilt residuals against centered ``||z||^2`` across all 18
    points (using ``anchor_center`` and ``sobol_06`` to identify radial curvature).
    """
    res4_pts = [p for p in design_points if p.name.startswith("res4_")]
    z_res4 = np.asarray(
        [2.0 * np.asarray(p.unit, dtype=float) - 1.0 for p in res4_pts], dtype=float
    )
    b_res4 = res4_pairwise_block_matrix(z_res4)
    # Exact orthogonal inverse for Res-IV main & pairwise blocks.
    pinv_z = np.linalg.pinv(z_res4)
    pinv_b = np.linalg.pinv(b_res4)

    all_z = np.asarray(
        [2.0 * np.asarray(p.unit, dtype=float) - 1.0 for p in design_points],
        dtype=float,
    )
    r2_all = np.sum(all_z * all_z, axis=1)
    r2_centered = r2_all - float(np.mean(r2_all))

    n_inst = len(instances)
    main_mat = np.zeros((n_inst, 6), dtype=float)
    block_mat = np.zeros((n_inst, len(BLOCK_SPECS)), dtype=float)
    centered_map: dict[str, dict[str, float]] = {}

    rad_x_parts: list[np.ndarray] = []
    rad_y_parts: list[np.ndarray] = []
    for idx, inst in enumerate(instances):
        raw_vals = np.asarray(
            [float(arm_means[inst][p.name]) for p in design_points], dtype=float
        )
        y_c = raw_vals - float(np.mean(raw_vals))
        centered_map[inst] = {
            p.name: float(y_c[j]) for j, p in enumerate(design_points)
        }

        y_res4 = np.asarray([centered_map[inst][p.name] for p in res4_pts], dtype=float)
        s_vec = pinv_z @ y_res4
        b_vec = pinv_b @ y_res4
        main_mat[idx] = s_vec
        block_mat[idx] = b_vec

        # Residual after removing instance linear tilt isolates radial curvature.
        resid = y_c - all_z @ s_vec
        rad_x_parts.append(r2_centered)
        rad_y_parts.append(resid)

    rad_x = np.concatenate(rad_x_parts)
    rad_y = np.concatenate(rad_y_parts)
    denom = float(np.dot(rad_x, rad_x))
    gamma_rad = float(np.dot(rad_x, rad_y) / denom) if denom > 1e-12 else 0.0
    return main_mat, block_mat, gamma_rad, centered_map


def fit_feature_selector(
    *,
    instances: Sequence[str],
    instance_feature_map: Mapping[str, Mapping[str, float]],
    arm_means: Mapping[str, Mapping[str, float]],
    design_points: Sequence[surface_space.DesignPoint],
    feature_names: Sequence[str] = SELECTOR_FEATURES,
) -> dict[str, Any]:
    """Fit per-axis RidgeCV slope models and evaluate leave-one-instance-out CV.

    Inside each outer leave-one-instance-out fold, ``RidgeCV`` selects its penalty
    alpha using analytic leave-one-out CV on the remaining training instances only.
    """
    axis_names = surface_space.default_surface_space().axis_names
    res4_pts = [p for p in design_points if p.name.startswith("res4_")]
    z_res4 = np.asarray(
        [2.0 * np.asarray(p.unit, dtype=float) - 1.0 for p in res4_pts], dtype=float
    )

    main_mat, block_mat, gamma_rad, centered_map = _estimate_instance_slopes_and_rad(
        instances, arm_means, design_points
    )
    x_all = np.asarray(
        [[float(instance_feature_map[i][f]) for f in feature_names] for i in instances],
        dtype=float,
    )
    n_inst = len(instances)

    # Strict nested Leave-One-Instance-Out CV (zero arm-level leakage).
    loio_pred_adapt = np.zeros_like(main_mat)
    loio_pred_inter = np.zeros_like(main_mat)
    surf_true_all: list[np.ndarray] = []
    surf_adapt_all: list[np.ndarray] = []
    surf_inter_all: list[np.ndarray] = []
    loio_regret_adapt: list[float] = []
    loio_regret_inter: list[float] = []

    for hold in range(n_inst):
        tr_idx = [i for i in range(n_inst) if i != hold]
        x_tr, mean_tr, sd_tr, lo_c, hi_c = _standardize_and_clip_train(x_all[tr_idx])
        x_ho = np.clip((x_all[hold] - mean_tr) / sd_tr, lo_c, hi_c)

        # Estimate fold radial curvature strictly on training instances.
        tr_insts = [instances[i] for i in tr_idx]
        _, _, fold_gamma, _ = _estimate_instance_slopes_and_rad(
            tr_insts, arm_means, design_points
        )

        s_hat = np.zeros(6, dtype=float)
        s_bar = np.mean(main_mat[tr_idx], axis=0)
        for j in range(6):
            reg = RidgeCV(alphas=RIDGE_ALPHAS).fit(x_tr, main_mat[tr_idx, j])
            s_hat[j] = float(reg.predict(x_ho[None, :])[0])
        loio_pred_adapt[hold] = s_hat
        loio_pred_inter[hold] = s_bar

        # Evaluate centered 16-arm Res-IV surface predictions on held-out instance.
        ho_inst = instances[hold]
        y_ho_res4 = np.asarray(
            [centered_map[ho_inst][p.name] for p in res4_pts], dtype=float
        )
        y_ho_c = y_ho_res4 - float(np.mean(y_ho_res4))
        surf_true_all.append(y_ho_c)
        surf_adapt_all.append(z_res4 @ s_hat)
        surf_inter_all.append(z_res4 @ s_bar)

        # Expected linear payoff of chosen interior unit points on held-out slopes.
        u_ad = slopes_to_unit(s_hat, gamma_rad=fold_gamma)
        u_in = slopes_to_unit(s_bar, gamma_rad=fold_gamma)
        z_ad = 2.0 * np.asarray(u_ad, dtype=float) - 1.0
        z_in = 2.0 * np.asarray(u_in, dtype=float) - 1.0
        s_true = main_mat[hold]
        best_lin = float(np.sum(np.abs(s_true)) * Z_BOUND)
        loio_regret_adapt.append(best_lin - float(s_true @ z_ad))
        loio_regret_inter.append(best_lin - float(s_true @ z_in))

    def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    # Centered 16-arm surface R^2 pooled across held-out instances.
    y_st = np.concatenate(surf_true_all)
    y_sa = np.concatenate(surf_adapt_all)
    y_si = np.concatenate(surf_inter_all)
    adapt_surf_r2 = _r2(y_st, y_sa)
    inter_surf_r2 = _r2(y_st, y_si)

    # Fit final frozen model on all N training instances.
    x_std, f_mean, f_sd, lo_clip, hi_clip = _standardize_and_clip_train(x_all)
    intercepts: list[float] = []
    weights: list[list[float]] = []
    chosen_alphas: list[float] = []
    for j in range(6):
        reg = RidgeCV(alphas=RIDGE_ALPHAS).fit(x_std, main_mat[:, j])
        intercepts.append(float(reg.intercept_))
        coef_arr = np.asarray(reg.coef_, dtype=float).ravel()
        weights.append([float(w) for w in coef_arr])
        assert reg.alpha_ is not None
        chosen_alphas.append(float(reg.alpha_))

    pooled_slopes = np.mean(main_mat, axis=0)
    universal_unit = slopes_to_unit(pooled_slopes, gamma_rad=gamma_rad)

    return {
        "feature_names": list(feature_names),
        "axis_names": list(axis_names),
        "feature_mean": {f: float(f_mean[i]) for i, f in enumerate(feature_names)},
        "feature_sd": {f: float(f_sd[i]) for i, f in enumerate(feature_names)},
        "clip_low_z": {f: float(lo_clip[i]) for i, f in enumerate(feature_names)},
        "clip_high_z": {f: float(hi_clip[i]) for i, f in enumerate(feature_names)},
        "intercepts": intercepts,
        "weights": weights,
        "chosen_alphas": chosen_alphas,
        "gamma_rad": float(gamma_rad),
        "pooled_slopes": {axis_names[j]: float(pooled_slopes[j]) for j in range(6)},
        "universal_unit": list(universal_unit),
        "per_instance_main_slopes": {
            inst: {axis_names[j]: float(main_mat[i, j]) for j in range(6)}
            for i, inst in enumerate(instances)
        },
        "per_instance_block_slopes": {
            inst: {
                BLOCK_NAMES[b]: float(block_mat[i, b]) for b in range(len(BLOCK_NAMES))
            }
            for i, inst in enumerate(instances)
        },
        "loio_cv": {
            "adaptive_r2": float(adapt_surf_r2),
            "intercept_only_r2": float(inter_surf_r2),
            "adaptive_slope_r2": float(_r2(main_mat, loio_pred_adapt)),
            "intercept_only_slope_r2": float(_r2(main_mat, loio_pred_inter)),
            "mean_regret_adaptive": float(np.mean(loio_regret_adapt)),
            "mean_regret_intercept_only": float(np.mean(loio_regret_inter)),
            "beats_intercept_only": bool(adapt_surf_r2 > inter_surf_r2),
        },
    }


def predict_slopes(
    fit: Mapping[str, Any], instance_feats: Mapping[str, float]
) -> np.ndarray:
    """Predicts 6D main-effect slopes for an instance with clipped standardization."""
    fnames: Sequence[str] = fit["feature_names"]
    x_z = np.empty(len(fnames), dtype=float)
    for i, f in enumerate(fnames):
        z = (float(instance_feats[f]) - float(fit["feature_mean"][f])) / max(
            float(fit["feature_sd"][f]), 1e-12
        )
        lo = float(fit["clip_low_z"][f])
        hi = float(fit["clip_high_z"][f])
        x_z[i] = float(np.clip(z, lo, hi))
    w_mat = np.asarray(fit["weights"], dtype=float)  # (6, n_feat)
    b_vec = np.asarray(fit["intercepts"], dtype=float)  # (6,)
    return b_vec + w_mat @ x_z


def predict_unit(
    fit: Mapping[str, Any], instance_feats: Mapping[str, float]
) -> tuple[float, ...]:
    """Predicts a continuous interior 6D unit point in [0.15, 0.85]^6."""
    s_hat = predict_slopes(fit, instance_feats)
    return slopes_to_unit(s_hat, gamma_rad=float(fit["gamma_rad"]))


def _bh_fdr(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted q-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(np.asarray(p_values, dtype=float))
    q_sorted = np.empty(m, dtype=float)
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = int(order[rank_rev])
        rank = rank_rev + 1
        val = min(running_min, float(p_values[idx]) * float(m) / float(rank))
        running_min = val
        q_sorted[rank_rev] = min(1.0, max(0.0, val))
    out = [0.0] * m
    for pos, idx in enumerate(order):
        out[int(idx)] = float(q_sorted[pos])
    return out


def _corr_entry(
    feature: str, term: str, x: np.ndarray, y: np.ndarray
) -> dict[str, Any]:
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return {
            "feature": feature,
            "term": term,
            "pearson_r": 0.0,
            "pearson_p": 1.0,
            "spearman_rho": 0.0,
            "spearman_p": 1.0,
            "max_loo_delta_r": 0.0,
        }
    # SciPy type stubs vary across versions for pearsonr/spearmanr return types.
    p_res: Any = pearsonr(x, y)
    s_res: Any = spearmanr(x, y)
    r_val, p_val = float(p_res[0]), float(p_res[1])
    rho_val, rho_p = float(s_res[0]), float(s_res[1])
    # Leave-one-instance-out sensitivity check on Pearson r.
    max_delta = 0.0
    n = len(x)
    if n >= 4:
        for hold in range(n):
            mask = np.arange(n) != hold
            if float(np.std(x[mask])) < 1e-12 or float(np.std(y[mask])) < 1e-12:
                continue
            r_loo_res: Any = pearsonr(x[mask], y[mask])
            r_loo = float(r_loo_res[0])
            max_delta = max(max_delta, abs(r_val - r_loo))
    return {
        "feature": feature,
        "term": term,
        "pearson_r": r_val,
        "pearson_p": p_val,
        "spearman_rho": rho_val,
        "spearman_p": rho_p,
        "max_loo_delta_r": float(max_delta),
    }


def compute_feature_correlations(
    *,
    instances: Sequence[str],
    all_features: Mapping[str, Mapping[str, float]],
    main_slopes: Mapping[str, Mapping[str, float]],
    block_slopes: Mapping[str, Mapping[str, float]],
    confirmatory_features: Sequence[str] = SELECTOR_FEATURES,
) -> dict[str, Any]:
    """Compute confirmatory (6 features x 6 axes) and exploratory FDR correlations.

    Applies Benjamini-Hochberg false-discovery-rate adjustment separately to the
    36-test confirmatory family and the wider exploratory family over all
    non-constant features.
    """
    axis_names = surface_space.default_surface_space().axis_names
    all_fnames = sorted(next(iter(all_features.values())).keys())

    dropped_const: list[str] = []
    active_fnames: list[str] = []
    for fn in all_fnames:
        vals = np.asarray([float(all_features[i][fn]) for i in instances], dtype=float)
        if float(np.std(vals)) < 1e-12:
            dropped_const.append(fn)
        else:
            active_fnames.append(fn)

    # Confirmatory family: 6 selected geometric features x 6 main axes = 36 tests.
    conf_rows: list[dict[str, Any]] = []
    for fn in confirmatory_features:
        x = np.asarray([float(all_features[i][fn]) for i in instances], dtype=float)
        for ax in axis_names:
            y = np.asarray([float(main_slopes[i][ax]) for i in instances], dtype=float)
            conf_rows.append(_corr_entry(fn, ax, x, y))
    conf_q = _bh_fdr([float(r["pearson_p"]) for r in conf_rows])
    for row, qv in zip(conf_rows, conf_q, strict=True):
        row["fdr_q"] = qv
    conf_rows.sort(key=lambda r: float(r["pearson_p"]))

    # Exploratory family: all non-constant features x (6 main + 7 orthogonal blocks).
    exp_rows: list[dict[str, Any]] = []
    for fn in active_fnames:
        x = np.asarray([float(all_features[i][fn]) for i in instances], dtype=float)
        for ax in axis_names:
            y = np.asarray([float(main_slopes[i][ax]) for i in instances], dtype=float)
            exp_rows.append(_corr_entry(fn, ax, x, y))
        for blk in BLOCK_NAMES:
            y = np.asarray(
                [float(block_slopes[i][blk]) for i in instances], dtype=float
            )
            exp_rows.append(_corr_entry(fn, blk, x, y))
    exp_q = _bh_fdr([float(r["pearson_p"]) for r in exp_rows])
    for row, qv in zip(exp_rows, exp_q, strict=True):
        row["fdr_q"] = qv
    exp_rows.sort(key=lambda r: float(r["pearson_p"]))

    return {
        "n_instances": len(instances),
        "dropped_constant_features": dropped_const,
        "confirmatory_family_size": len(conf_rows),
        "exploratory_family_size": len(exp_rows),
        "confirmatory_36": conf_rows,
        "exploratory_top25": exp_rows[:25],
    }


def stratified_paired_summary(
    arm_by_inst: Mapping[str, Sequence[float]],
    ctrl_by_inst: Mapping[str, Sequence[float]],
    *,
    draws: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Within-instance stratified paired CI (df=sum(n_i-1)) + instance-mean CI."""
    insts = sorted(arm_by_inst.keys())
    k = len(insts)
    if k == 0:
        raise ValueError("arm_by_inst must be non-empty")

    per_inst: dict[str, dict[str, float]] = {}
    inst_means: list[float] = []
    within_var_terms: list[float] = []
    total_df = 0
    all_diffs: list[np.ndarray] = []

    for inst in insts:
        a = np.asarray(arm_by_inst[inst], dtype=float)
        c = np.asarray(ctrl_by_inst[inst], dtype=float)
        if len(a) != len(c) or len(a) == 0:
            raise ValueError(f"{inst}: arm and ctrl length mismatch")
        d = a - c
        all_diffs.append(d)
        per_inst[inst] = cold_benchmark.paired_seed_summary(
            arm_by_inst[inst], ctrl_by_inst[inst], draws=draws, seed=seed
        )
        inst_means.append(float(np.mean(d)))
        n_i = len(d)
        if n_i > 1:
            s2_i = float(np.var(d, ddof=1))
            within_var_terms.append(s2_i / float(n_i))
            total_df += n_i - 1
        else:
            within_var_terms.append(0.0)

    pooled_mean = float(np.mean(inst_means))
    # Stratified variance of the equal-weight mean: (1/K^2) * sum_i (s_i^2 / n_i).
    strat_se = math.sqrt(float(np.sum(within_var_terms))) / float(k)
    t_strat = float(student_t.ppf(0.975, df=total_df)) if total_df > 0 else 0.0
    strat_lo = pooled_mean - t_strat * strat_se
    strat_hi = pooled_mean + t_strat * strat_se

    # Conservative instance-level CI treating the K instances as random draws (df=K-1).
    inst_arr = np.asarray(inst_means, dtype=float)
    inst_sd = float(np.std(inst_arr, ddof=1)) if k > 1 else 0.0
    inst_se = inst_sd / math.sqrt(float(k)) if k > 1 else 0.0
    t_inst = float(student_t.ppf(0.975, df=k - 1)) if k > 1 else 0.0
    inst_lo = pooled_mean - t_inst * inst_se
    inst_hi = pooled_mean + t_inst * inst_se

    flat_d = np.concatenate(all_diffs)
    w_p = logs.guarded_wilcoxon(flat_d.tolist())
    return {
        "n_instances": k,
        "total_pairs": len(flat_d),
        "strat_df": total_df,
        "pooled_mean_diff": pooled_mean,
        "pooled_median_diff": float(np.median(flat_d)),
        "strat_se": float(strat_se),
        "strat_ci_low": float(strat_lo),
        "strat_ci_high": float(strat_hi),
        "instance_mean_se": float(inst_se),
        "instance_ci_low": float(inst_lo),
        "instance_ci_high": float(inst_hi),
        "wins": float(np.sum(flat_d > 1e-9)),
        "losses": float(np.sum(flat_d < -1e-9)),
        "ties": float(np.sum(np.abs(flat_d) <= 1e-9)),
        "wilcoxon_p": w_p,
        "per_instance": per_inst,
    }


def classify_stage2_outcome(
    *,
    fs_vs_swap: Mapping[str, float],
    s06_vs_swap: Mapping[str, float],
    univ_vs_swap: Mapping[str, float],
    fs_vs_best_fixed: Mapping[str, float],
    per_inst_fs_vs_best_fixed: Mapping[str, float],
    stage1_loio_beats_intercept: bool,
) -> str:
    """Classify Stage 2 results into ``Outcome A``, ``Outcome B``, or ``Outcome C``.

    Thresholds are in density percentage points (0-100):
    - ``Outcome A``: ``feature_selected`` beats ``swap`` (>= +0.20, CI > 0) and beats
      the better fixed 6D arm (either >= +0.10 with CI > 0, or positive pooled with
      >= 3/4 instances positive, worst >= -0.15, and Stage 1 LOIO-CV beating constant).
    - ``Outcome B``: at least one 6D arm beats ``swap`` (>= +0.15, CI > 0), but
      per-instance adaptation does not beat the best fixed point.
    - ``Outcome C``: no 6D arm reliably beats ``swap``.
    """
    fs_beats_swap = (
        float(fs_vs_swap["pooled_mean_diff"]) >= 0.20
        and float(fs_vs_swap["strat_ci_low"]) > 0.0
    )
    strong_adapt = (
        float(fs_vs_best_fixed["pooled_mean_diff"]) >= 0.10
        and float(fs_vs_best_fixed["strat_ci_low"]) > 0.0
    )
    n_pos = sum(1 for v in per_inst_fs_vs_best_fixed.values() if float(v) > 0.0)
    worst_inst = min(float(v) for v in per_inst_fs_vs_best_fixed.values())
    fallback_adapt = (
        float(fs_vs_best_fixed["pooled_mean_diff"]) > 0.0
        and n_pos >= 3
        and worst_inst >= -0.15
        and stage1_loio_beats_intercept
    )
    if fs_beats_swap and (strong_adapt or fallback_adapt):
        return "Outcome A"

    any_6d_beats_swap = any(
        float(s["pooled_mean_diff"]) >= 0.15 and float(s["strat_ci_low"]) > 0.0
        for s in (fs_vs_swap, s06_vs_swap, univ_vs_swap)
    )
    if any_6d_beats_swap:
        return "Outcome B"
    return "Outcome C"


def _verify_integrity(record: str, rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Enforce feasibility, zero overlap, density parity, and cold-start checks."""
    return geometry.verify_solutions(
        rows, repo_root=runner.REPOSITORY_ROOT, cold_start=True, record=record
    )


def _run_batched(
    record: str,
    jobs: Sequence[runner.Job],
    deadline: float | None,
) -> list[dict[str, Any]]:
    return runner.run_batched(record, jobs, output_root=OUTPUT_DIR, deadline=deadline)


def _kick_diagnostics(
    record: str, rows: Sequence[dict[str, Any]]
) -> dict[str, dict[str, dict[str, float]]]:
    return logs.cold_kick_diagnostics(record, rows, output_root=OUTPUT_DIR)


def run_trial() -> dict[str, Any]:
    """Run an 8-run (~1 min) cold-start smoke check on ``gardeyn4`` and ``gardeyn7``."""
    record = "fmap1-trial"
    space = surface_space.default_surface_space()
    all_pts = build_stage1_design(space)
    trial_pts = [p for p in all_pts if p.name in {"sobol_06", "res4_00", "res4_15"}]
    default_swap, arm_cfgs = _write_arm_configs(
        OUTPUT_DIR / f"{record}-configs", space, trial_pts
    )

    # Verify res4_00 and res4_15 actually wrote distinct configs.
    c0 = json.loads(arm_cfgs["res4_00"].read_text(encoding="utf-8"))
    c15 = json.loads(arm_cfgs["res4_15"].read_text(encoding="utf-8"))
    assert c0 != c15, "res4_00 and res4_15 configs must differ"

    trial_specs = (
        ("gardeyn4", TRIAL_SEEDS[0]),
        ("gardeyn7", TRIAL_SEEDS[1]),
    )
    trial_arms = ("swap", "sobol_06", "res4_00", "res4_15")
    jobs: list[runner.Job] = []
    for inst, seed in trial_specs:
        source = runner.instance_path(inst)
        for arm in trial_arms:
            cfg = default_swap if arm == "swap" else arm_cfgs[arm]
            jobs.append(
                runner.Job(
                    key=f"fmap1-tr-{inst}-s{seed}-{arm}",
                    input_path=source,
                    seed=seed,
                    explore=24,
                    compress=6,
                    binary=STRATEGY_BINARY,
                    extra=(("instance", inst), ("arm", arm)),
                    flags=("--strategy-config", str(cfg.resolve())),
                )
            )

    rows = _run_batched(record, jobs, deadline=None)
    meta = _verify_integrity(record, rows)
    kicks = _kick_diagnostics(record, rows)

    total_rep = 0.0
    total_fail = 0.0
    for inst, _ in trial_specs:
        for arm in trial_arms:
            kind = "swap" if arm == "swap" else "continuous_soft"
            stat = kicks.get(f"{inst} | {arm}", {}).get(kind, {})
            n_k = float(stat.get("kicks", 0.0))
            n_r = float(stat.get("repaired", 0.0))
            assert n_k >= 2.0, (
                f"trial meaning check failed: {inst} | {arm} fired only {n_k} kicks"
            )
            total_rep += n_r
            total_fail += n_k - n_r
    assert total_rep > 0.0, "trial parsed zero repaired kicks"
    assert total_fail > 0.0, "trial parsed zero failed kicks"

    # End-to-end pipeline dry run: synthetic Stage 1 -> FeatureSelector -> Stage 2.
    feats = instance_features.extract_all_instances()
    rng = np.random.default_rng(123)
    syn_means = {
        inst: {p.name: 75.0 + float(rng.normal(0.0, 0.3)) for p in all_pts}
        for inst in STAGE1_INSTANCES
    }
    syn_fit = fit_feature_selector(
        instances=STAGE1_INSTANCES,
        instance_feature_map=feats,
        arm_means=syn_means,
        design_points=all_pts,
    )
    exported_units = {
        inst: predict_unit(syn_fit, feats[inst]) for inst in STAGE2_INSTANCES
    }
    for inst, u in exported_units.items():
        assert all(TRUST_LOW <= val <= TRUST_HIGH for val in u), (
            f"predicted unit out of trust box for {inst}: {u}"
        )

    result = {
        "record": record,
        "meta": meta,
        "runs": [
            {
                "key": r["key"],
                "instance": r["instance"],
                "arm": r["arm"],
                "seed": r["seed"],
                "explore_density": r["explore_density"],
                "density": r["density"],
                "evals_m": round(float(r["evals_per_second"]) / 1e6, 3),
            }
            for r in rows
        ],
        "kicks": kicks,
        "total_repaired": total_rep,
        "total_failed": total_fail,
        "dry_run_exported_units": {k: list(v) for k, v in exported_units.items()},
    }
    out_path = OUTPUT_DIR / f"{record}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def analyze_stage1(
    record: str,
    rows: Sequence[dict[str, Any]],
    design_points: Sequence[surface_space.DesignPoint],
    *,
    expected_instances: Sequence[str] = STAGE1_INSTANCES,
    expected_seeds: Sequence[int] = STAGE1_SEEDS,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Analyze Stage 1 runs, feature correlations, and the fitted selector."""
    meta = _verify_integrity(record, rows)
    kicks = _kick_diagnostics(record, rows)

    # Aggregate seed-averaged final density per (instance, arm).
    by_ia: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_inst_seeds: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        inst = str(r["instance"])
        arm = str(r["arm"])
        by_ia[(inst, arm)].append(float(r["density"]))
        by_inst_seeds[inst].add(int(r["seed"]))

    arm_means: dict[str, dict[str, float]] = {}
    swap_means: dict[str, float] = {}
    missing_cells: list[str] = []
    for inst in expected_instances:
        arm_means[inst] = {}
        if (inst, "swap") not in by_ia:
            missing_cells.append(f"{inst}:swap")
        else:
            swap_means[inst] = float(np.mean(by_ia[(inst, "swap")]))
        for pt in design_points:
            if (inst, pt.name) not in by_ia:
                missing_cells.append(f"{inst}:{pt.name}")
            else:
                arm_means[inst][pt.name] = float(np.mean(by_ia[(inst, pt.name)]))

    if missing_cells:
        raise RuntimeError(
            f"{record}: incomplete Stage 1 cells ({len(missing_cells)} missing): "
            f"{missing_cells[:8]}"
        )

    all_feats = instance_features.extract_all_instances()
    selector_fit = fit_feature_selector(
        instances=expected_instances,
        instance_feature_map=all_feats,
        arm_means=arm_means,
        design_points=design_points,
    )
    corr_res = compute_feature_correlations(
        instances=expected_instances,
        all_features=all_feats,
        main_slopes=selector_fit["per_instance_main_slopes"],
        block_slopes=selector_fit["per_instance_block_slopes"],
    )

    stage2_predictions = {
        inst: {
            "unit": list(predict_unit(selector_fit, all_feats[inst])),
            "predicted_slopes": [
                float(v) for v in predict_slopes(selector_fit, all_feats[inst])
            ],
        }
        for inst in STAGE2_INSTANCES
    }

    expected_runs = (
        len(expected_instances) * (len(design_points) + 1) * len(expected_seeds)
    )
    result = {
        "record": record,
        "meta": meta,
        "completed_runs": len(rows),
        "expected_runs": expected_runs,
        "truncated": len(rows) < expected_runs,
        "seeds_per_instance": {
            inst: sorted(by_inst_seeds[inst]) for inst in expected_instances
        },
        "swap_means": swap_means,
        "arm_means": arm_means,
        "selector_fit": selector_fit,
        "feature_correlations": corr_res,
        "stage2_predictions": stage2_predictions,
        "kicks": kicks,
    }
    out_path = OUTPUT_DIR / f"{record}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing {out_path}")
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def analyze_stage2(
    record: str,
    rows: Sequence[dict[str, Any]],
    stage1_loio_beats_intercept: bool,
    *,
    expected_instances: Sequence[str] = STAGE2_INSTANCES,
    expected_seeds: Sequence[int] = STAGE2_SEEDS,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Analyze Stage 2 held-out 4-arm runs with stratified and instance-level CIs."""
    meta = _verify_integrity(record, rows)
    kicks = _kick_diagnostics(record, rows)

    texts = {
        str(r["key"]): logs.log_text(record, str(r["key"]), output_root=OUTPUT_DIR)
        for r in rows
    }
    views = logs.build_cold_trajectory_views(rows, texts, STAGE2_READS)

    by_ias: dict[tuple[str, str, int], dict[str, Any]] = {
        (str(r["instance"]), str(r["arm"]), int(r["seed"])): r for r in rows
    }

    complete_seeds: dict[str, list[int]] = {}
    missing_seeds: dict[str, list[int]] = {}
    for inst in expected_instances:
        ok = [
            s
            for s in expected_seeds
            if all((inst, a, s) in by_ias for a in STAGE2_ARMS)
        ]
        complete_seeds[inst] = ok
        missing_seeds[inst] = [s for s in expected_seeds if s not in ok]
        if not ok:
            raise RuntimeError(f"{record}/{inst}: zero complete 4-arm waves")

    def _compare(arm_a: str, arm_b: str, view: str) -> dict[str, Any]:
        vmap = views[view]
        a_by_i = {
            inst: [
                vmap[str(by_ias[(inst, arm_a, s)]["key"])] for s in complete_seeds[inst]
            ]
            for inst in expected_instances
        }
        b_by_i = {
            inst: [
                vmap[str(by_ias[(inst, arm_b, s)]["key"])] for s in complete_seeds[inst]
            ]
            for inst in expected_instances
        }
        return stratified_paired_summary(a_by_i, b_by_i)

    comparisons_by_view: dict[str, dict[str, Any]] = {}
    for view in views:
        comparisons_by_view[view] = {
            "feature_selected_vs_swap": _compare("feature_selected", "swap", view),
            "sobol_06_vs_swap": _compare("sobol_06", "swap", view),
            "universal_best_vs_swap": _compare("universal_best", "swap", view),
            "feature_selected_vs_sobol_06": _compare(
                "feature_selected", "sobol_06", view
            ),
            "feature_selected_vs_universal_best": _compare(
                "feature_selected", "universal_best", view
            ),
        }

    # Compare feature_selected against the stronger of the two fixed arms.
    fin = comparisons_by_view["final"]
    best_fixed_name = (
        "sobol_06"
        if fin["sobol_06_vs_swap"]["pooled_mean_diff"]
        >= fin["universal_best_vs_swap"]["pooled_mean_diff"]
        else "universal_best"
    )
    fs_vs_bf_key = f"feature_selected_vs_{best_fixed_name}"
    per_inst_fs_bf = {
        inst: float(fin[fs_vs_bf_key]["per_instance"][inst]["mean_diff"])
        for inst in expected_instances
    }
    verdict = classify_stage2_outcome(
        fs_vs_swap=fin["feature_selected_vs_swap"],
        s06_vs_swap=fin["sobol_06_vs_swap"],
        univ_vs_swap=fin["universal_best_vs_swap"],
        fs_vs_best_fixed=fin[fs_vs_bf_key],
        per_inst_fs_vs_best_fixed=per_inst_fs_bf,
        stage1_loio_beats_intercept=stage1_loio_beats_intercept,
    )

    result = {
        "record": record,
        "meta": meta,
        "complete_seeds": complete_seeds,
        "missing_seeds": missing_seeds,
        "truncated": any(bool(v) for v in missing_seeds.values()),
        "best_fixed_arm": best_fixed_name,
        "verdict": verdict,
        "views": comparisons_by_view,
        "kicks": kicks,
    }
    out_path = OUTPUT_DIR / f"{record}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing {out_path}")
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_full(
    *,
    stage1_deadline_minutes: float = 246.0,
    total_deadline_minutes: float = 360.0,
) -> dict[str, Any]:
    """Run Stage 1 mapping, freeze selector configs, and run Stage 2 confirmation."""
    t0 = time.monotonic()
    s1_deadline = t0 + stage1_deadline_minutes * 60.0
    total_deadline = t0 + total_deadline_minutes * 60.0

    space = surface_space.default_surface_space()
    design_pts = build_stage1_design(space)

    # Stage 1: map the 6D space across the 10 training benchmark problems.
    s1_record = "fmap1-map"
    default_swap, s1_cfgs = _write_arm_configs(
        OUTPUT_DIR / f"{s1_record}-configs", space, design_pts
    )
    s1_jobs = stage1_jobs(default_swap_cfg=default_swap, arm_cfgs=s1_cfgs)
    s1_rows = _run_batched(s1_record, s1_jobs, deadline=s1_deadline)
    s1_res = analyze_stage1(s1_record, s1_rows, design_pts, overwrite=False)

    # Freeze Stage 2 configs strictly from Stage 1 fit.
    s2_record = "fmap1-confirm"
    s2_cfg_dir = OUTPUT_DIR / f"{s2_record}-configs"
    s2_swap = runner.write_json_config(
        s2_cfg_dir / "default_swap.json", strategy_suite.default_strategy_config()
    )
    s2_sobol06 = runner.write_json_config(
        s2_cfg_dir / "sobol_06.json", space.to_config(SOBOL_06_UNIT)
    )
    univ_u = tuple(float(v) for v in s1_res["selector_fit"]["universal_unit"])
    s2_univ = runner.write_json_config(
        s2_cfg_dir / "universal_best.json", space.to_config(univ_u)
    )

    arm_cfgs_by_inst: dict[str, dict[str, Path]] = {}
    for inst in STAGE2_INSTANCES:
        u_pred = tuple(float(v) for v in s1_res["stage2_predictions"][inst]["unit"])
        p_cfg = runner.write_json_config(
            s2_cfg_dir / f"feature_selected_{inst}.json", space.to_config(u_pred)
        )
        arm_cfgs_by_inst[inst] = {
            "swap": s2_swap,
            "sobol_06": s2_sobol06,
            "universal_best": s2_univ,
            "feature_selected": p_cfg,
        }

    s2_jobs = stage2_jobs(arm_cfgs_by_inst=arm_cfgs_by_inst)
    s2_rows = _run_batched(s2_record, s2_jobs, deadline=total_deadline)
    s2_res = analyze_stage2(
        s2_record,
        s2_rows,
        stage1_loio_beats_intercept=bool(
            s1_res["selector_fit"]["loio_cv"]["beats_intercept_only"]
        ),
        overwrite=False,
    )
    return {"stage1": s1_res, "stage2": s2_res}


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Run multi-instance 6D feature mapping and adaptive selector test."
    )
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--stage1-deadline-minutes", type=float, default=246.0)
    parser.add_argument("--total-deadline-minutes", type=float, default=360.0)
    args = parser.parse_args(argv)

    if args.trial:
        res = run_trial()
    else:
        res = run_full(
            stage1_deadline_minutes=args.stage1_deadline_minutes,
            total_deadline_minutes=args.total_deadline_minutes,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
