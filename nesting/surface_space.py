"""Extensible N-D continuous strategy space, Sobol sampler, and surrogate analyzer.

Maps normalized coordinates ``u in [0, 1]^D`` onto Sparrow strategy JSON configs,
samples space-filling designs, fits leave-one-out cross-validated Ridge and
Gaussian Process response surfaces, and searches for a guarded optimum.
"""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge, RidgeCV

from nesting import strategy_suite

TransformName = Literal["linear", "power2", "int_round"]
RIDGE_ALPHAS: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


@dataclass(frozen=True)
class AxisSpec:
    """One normalized continuous dimension mapping ``u in [0, 1]`` to config."""

    name: str
    low: float
    high: float
    transform: TransformName
    apply: Callable[[dict[str, Any], float], None]
    description: str = ""

    def from_unit(self, u: float) -> float:
        """Maps normalized ``u in [0, 1]`` to the physical parameter value."""
        if not (0.0 <= u <= 1.0) or math.isnan(u):
            raise ValueError(f"axis {self.name!r}: u={u} outside [0, 1]")
        if self.transform == "linear":
            return self.low + (self.high - self.low) * u
        if self.transform == "power2":
            return self.low + (self.high - self.low) * (u * u)
        if self.transform == "int_round":
            return float(round(self.low + (self.high - self.low) * u))
        raise ValueError(f"unsupported transform: {self.transform}")

    def to_unit(self, value: float) -> float:
        """Inverts a physical value in ``[low, high]`` back to ``u in [0, 1]``."""
        span = self.high - self.low
        if span <= 0.0:
            raise ValueError(
                f"axis {self.name!r}: invalid bounds [{self.low}, {self.high}]"
            )
        frac = (value - self.low) / span
        # Allow 1e-6 floating-point overshoot at bounds before clamping into [0, 1].
        if frac < -1e-6 or frac > 1.0 + 1e-6:
            raise ValueError(
                f"axis {self.name!r}: value={value} outside [{self.low}, {self.high}]"
            )
        frac = min(1.0, max(0.0, frac))
        if self.transform == "power2":
            return math.sqrt(frac)
        return frac


@dataclass(frozen=True)
class DesignPoint:
    """One concrete point in an N-D continuous strategy space."""

    name: str
    unit: tuple[float, ...]
    physical: dict[str, float]
    kind: Literal["anchor", "sobol"]


class ContinuousSpace:
    """Immutable, extensible N-D continuous strategy space."""

    def __init__(
        self,
        axes: Sequence[AxisSpec],
        base_config_fn: Callable[[], dict[str, Any]],
    ) -> None:
        names = [a.name for a in axes]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate axis names in space: {names}")
        if not axes:
            raise ValueError("ContinuousSpace requires at least one AxisSpec")
        self.axes: tuple[AxisSpec, ...] = tuple(axes)
        self._base_config_fn = base_config_fn

    @property
    def dim(self) -> int:
        return len(self.axes)

    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.axes)

    def extend(self, *extra_axes: AxisSpec) -> ContinuousSpace:
        """Returns a new space with extra dimensions appended (non-mutating)."""
        return ContinuousSpace((*self.axes, *extra_axes), self._base_config_fn)

    def to_physical(self, u: Sequence[float]) -> dict[str, float]:
        if len(u) != self.dim:
            raise ValueError(f"expected {self.dim} coordinates, got {len(u)}")
        return {
            axis.name: axis.from_unit(float(val))
            for axis, val in zip(self.axes, u, strict=True)
        }

    def from_physical(self, physical: Mapping[str, float]) -> tuple[float, ...]:
        return tuple(axis.to_unit(float(physical[axis.name])) for axis in self.axes)

    def to_config(self, u: Sequence[float]) -> dict[str, Any]:
        """Map normalized ``u in [0, 1]^D`` to a solver strategy JSON dict."""
        phys = self.to_physical(u)
        cfg = copy.deepcopy(self._base_config_fn())
        for axis in self.axes:
            axis.apply(cfg, phys[axis.name])
        return cfg

    def sample_design(
        self,
        n_sobol: int,
        seed: int = 42,
        anchors: Mapping[str, Sequence[float]] | None = None,
    ) -> list[DesignPoint]:
        """Builds named anchor corners plus balanced Sobol (2^m) or LHS points."""
        points: list[DesignPoint] = []
        if anchors:
            for name, u_seq in anchors.items():
                u_tup = tuple(float(v) for v in u_seq)
                points.append(
                    DesignPoint(
                        name=name,
                        unit=u_tup,
                        physical=self.to_physical(u_tup),
                        kind="anchor",
                    )
                )
        if n_sobol > 0:
            rng = np.random.default_rng(seed)
            # Use power-of-2 Sobol when possible, else space-filling LatinHypercube.
            is_pow2 = n_sobol >= 2 and (n_sobol & (n_sobol - 1)) == 0
            if is_pow2:
                sampler = qmc.Sobol(d=self.dim, scramble=True, rng=rng)
                raw = sampler.random_base2(round(math.log2(n_sobol)))
            else:
                lhs = qmc.LatinHypercube(
                    d=self.dim,
                    optimization="random-cd",
                    rng=rng,
                )
                raw = lhs.random(n_sobol)
            for idx, row in enumerate(raw):
                u_tup = tuple(float(np.clip(v, 0.0, 1.0)) for v in row)
                points.append(
                    DesignPoint(
                        name=f"sobol_{idx:02d}",
                        unit=u_tup,
                        physical=self.to_physical(u_tup),
                        kind="sobol",
                    )
                )
        return points


def base_continuous_config() -> dict[str, Any]:
    """Return the base continuous-kick strategy dict shared by all points in space.

    Fixes failure-pool and per-move sample-budget settings so points vary only along
    the registered continuous axes.
    """
    cfg = strategy_suite.default_strategy_config()
    cfg["target_selector"] = {
        "type": "blended_focus",
        "pieces": 3,
        "spatial_focus": 0.0,
        "randomness": 0.0,
    }
    cfg["kick_operator"] = {
        "type": "continuous_soft",
        "squeeze_density_scale": 0.0,
        "max_squeeze_delta": 0.035,
        "jitter_ratio": 0.0,
        "freeze_frac": 0.0,
        "soft_iters": 25,
        "ramp_steps": 3,
        "ramp_iters": 15,
    }
    cfg["soft_eval"] = {
        "mode": "soft_clear",
        "harden_mode": "soft_clear",
        "pair_rule": {"blend": {"leak": 1.0}},
    }
    cfg["candidate_policy"] = {"type": "colliding_unfrozen"}
    # Reset weights each step so squeeze_scale == 0 and > 0 share weight decay.
    cfg["weight_policy"] = {"type": "reset_each_step"}
    cfg["pool_policy"] = {"type": "normal_best", "stddev": 0.25}
    cfg["kick_controller"] = {
        "type": "fixed",
        "level": 0.0,
        "squeeze_delta": 0.0,
        "kick_share": 1.0,
    }
    cfg["sample_budget"] = {"type": "fixed", "scale": 1.0}
    return cfg


def _path_setter(
    *keys: str, as_int: bool = False
) -> Callable[[dict[str, Any], float], None]:
    def _apply(cfg: dict[str, Any], val: float) -> None:
        node: dict[str, Any] = cfg
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = round(val) if as_int else float(val)

    return _apply


def _set_leak(cfg: dict[str, Any], val: float) -> None:
    cfg["soft_eval"]["pair_rule"] = {"blend": {"leak": float(val)}}


def _set_sample_scale(cfg: dict[str, Any], val: float) -> None:
    cfg["sample_budget"] = {"type": "fixed", "scale": float(val)}


CORE_AXES: tuple[AxisSpec, ...] = (
    AxisSpec(
        name="softness",
        low=0.0,
        high=1.0,
        transform="power2",
        apply=_path_setter("kick_controller", "level"),
        description=(
            "Overlap penalty multiplier in [0, 1] during a kick"
            " (0 = ignored, 1 = solid)."
        ),
    ),
    AxisSpec(
        name="squeeze_scale",
        low=0.0,
        high=0.14,
        transform="linear",
        apply=_path_setter("kick_operator", "squeeze_density_scale"),
        description="Strip shrink ratio per kick: clamp(c * (1 - density), 0, 0.035).",
    ),
    AxisSpec(
        name="leak",
        low=0.0,
        high=1.0,
        transform="linear",
        apply=_set_leak,
        description=(
            "Softness spill to non-target pieces (0 = targets only, 1 = all pairs)."
        ),
    ),
    AxisSpec(
        name="spatial_focus",
        low=0.0,
        high=1.0,
        transform="linear",
        apply=_path_setter("target_selector", "spatial_focus"),
        description=(
            "Target selection blend (0 = largest colliding piece, 1 = local cluster)."
        ),
    ),
    AxisSpec(
        name="jitter_ratio",
        low=0.0,
        high=0.15,
        transform="power2",
        apply=_path_setter("kick_operator", "jitter_ratio"),
        description="Random initial target displacement as a fraction of strip height.",
    ),
    AxisSpec(
        name="freeze_frac",
        low=0.0,
        high=1.0,
        transform="linear",
        apply=_path_setter("kick_operator", "freeze_frac"),
        description=(
            "Fraction of soft relaxation steps during which targets stay immobile."
        ),
    ),
)

OPTIONAL_AXES: dict[str, AxisSpec] = {
    "n_pieces": AxisSpec(
        name="n_pieces",
        low=2.0,
        high=6.0,
        transform="int_round",
        apply=_path_setter("target_selector", "pieces", as_int=True),
        description="Number of pieces softened per perturbation (2..6).",
    ),
    "ramp_steps": AxisSpec(
        name="ramp_steps",
        low=1.0,
        high=6.0,
        transform="int_round",
        apply=_path_setter("kick_operator", "ramp_steps", as_int=True),
        description="Number of intermediate hardening stages back to solid.",
    ),
    "ramp_iters": AxisSpec(
        name="ramp_iters",
        low=5.0,
        high=30.0,
        transform="int_round",
        apply=_path_setter("kick_operator", "ramp_iters", as_int=True),
        description="Overlap-repair iterations per hardening stage.",
    ),
    "soft_iters": AxisSpec(
        name="soft_iters",
        low=10.0,
        high=50.0,
        transform="int_round",
        apply=_path_setter("kick_operator", "soft_iters", as_int=True),
        description="Overlap-repair iterations while pieces are softened.",
    ),
    "randomness": AxisSpec(
        name="randomness",
        low=0.0,
        high=1.0,
        transform="linear",
        apply=_path_setter("target_selector", "randomness"),
        description="Target-choice randomness in [0, 1] (0 = greedy, 1 = uniform).",
    ),
    "kick_share": AxisSpec(
        name="kick_share",
        low=0.2,
        high=1.0,
        transform="linear",
        apply=_path_setter("kick_controller", "kick_share"),
        description=(
            "Probability of using a soft perturbation instead of baseline swap."
        ),
    ),
    "sample_scale": AxisSpec(
        name="sample_scale",
        low=0.5,
        high=2.0,
        transform="linear",
        apply=_set_sample_scale,
        description="Multiplier on candidate placement samples tried per move.",
    ),
}


def default_surface_space() -> ContinuousSpace:
    """Return the default 6D continuous perturbation strategy space."""
    return ContinuousSpace(CORE_AXES, base_continuous_config)


def default_anchors(space: ContinuousSpace) -> dict[str, tuple[float, ...]]:
    """Return 4 reference points isolating softness, squeeze, clustering, and center.

    ``anchor_ghost_squeeze`` and ``anchor_solid_squeeze`` differ only in ``softness``
    (0 vs 1), ``anchor_soft_cluster`` enables local jitter without squeeze, and
    ``anchor_center`` sits at the unit midpoint 0.5 on every axis.
    """
    expected = (
        "softness",
        "squeeze_scale",
        "leak",
        "spatial_focus",
        "jitter_ratio",
        "freeze_frac",
    )
    if space.axis_names[: len(expected)] != expected:
        raise ValueError(
            f"default_anchors expects core axes {expected}, got {space.axis_names}"
        )
    extra = (0.5,) * (space.dim - len(expected))

    def _u(phys: Mapping[str, float]) -> tuple[float, ...]:
        core = tuple(
            axis.to_unit(phys[axis.name]) for axis in space.axes[: len(expected)]
        )
        return core + extra

    return {
        "anchor_ghost_squeeze": _u(
            {
                "softness": 0.0,
                "squeeze_scale": 0.065,
                "leak": 1.0,
                "spatial_focus": 0.0,
                "jitter_ratio": 0.0,
                "freeze_frac": 1.0,
            }
        ),
        "anchor_solid_squeeze": _u(
            {
                "softness": 1.0,
                "squeeze_scale": 0.065,
                "leak": 1.0,
                "spatial_focus": 0.0,
                "jitter_ratio": 0.0,
                "freeze_frac": 1.0,
            }
        ),
        "anchor_soft_cluster": _u(
            {
                "softness": 0.05,
                "squeeze_scale": 0.0,
                "leak": 0.0,
                "spatial_focus": 1.0,
                "jitter_ratio": 0.05,
                "freeze_frac": 0.0,
            }
        ),
        "anchor_center": (0.5,) * space.dim,
    }


def _features_main_quad(z: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Build linear plus pure-quadratic basis columns ``[z, z^2]`` (2D columns)."""
    d = z.shape[1]
    names = [f"lin:{i}" for i in range(d)] + [f"quad:{i}" for i in range(d)]
    return np.hstack([z, z * z]), names


def _features_main_pair(
    z: np.ndarray,
) -> tuple[np.ndarray, list[str], list[tuple[int, int]]]:
    """Build linear plus pairwise-interaction basis columns ``[z_i, z_i*z_j]``."""
    n, d = z.shape
    cols: list[np.ndarray] = [z]
    names: list[str] = [f"lin:{i}" for i in range(d)]
    pairs: list[tuple[int, int]] = []
    pair_cols: list[np.ndarray] = []
    for i in range(d):
        for j in range(i + 1, d):
            pairs.append((i, j))
            pair_cols.append((z[:, i] * z[:, j]).reshape(n, 1))
            names.append(f"int:{i}:{j}")
    if pair_cols:
        cols.append(np.hstack(pair_cols))
    return np.hstack(cols), names, pairs


def _build_basis(basis: str, z: np.ndarray) -> np.ndarray:
    if basis == "main_quad":
        x, _ = _features_main_quad(z)
        return x
    if basis == "main_pair":
        x, _, _ = _features_main_pair(z)
        return x
    raise ValueError(f"unknown RSM basis: {basis}")


def _fit_nested_ridge_loo(
    x: np.ndarray,
    y: np.ndarray,
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> tuple[float, RidgeCV, np.ndarray, float, float]:
    """Fits Ridge with strict nested LOO-CV (zero hyperparameter leakage).

    Inside each outer LOO fold ``i``, ``RidgeCV`` selects ``alpha`` solely on the
    remaining ``n - 1`` points before predicting the held-out point ``i``.
    """
    n = len(y)
    preds = np.empty(n, dtype=float)
    alpha_arr = np.asarray(alphas, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        inner = RidgeCV(alphas=alpha_arr, fit_intercept=True)
        inner.fit(x[mask], y[mask])
        preds[i] = float(inner.predict(x[i : i + 1])[0])

    final = RidgeCV(alphas=alpha_arr, fit_intercept=True)
    final.fit(x, y)
    var_y = float(np.var(y))
    mse = float(np.mean((y - preds) ** 2))
    loo_r2 = 1.0 - mse / var_y if var_y > 1e-12 else 0.0
    rho_res = spearmanr(y, preds)
    rho_val = float(rho_res.statistic)  # type: ignore[union-attr]
    if math.isnan(rho_val):
        rho_val = 0.0
    assert final.alpha_ is not None
    return float(final.alpha_), final, preds, float(loo_r2), float(rho_val)


def _fit_gp_nested_loo(u: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit an anisotropic Matern-5/2 Gaussian Process with nested leave-one-out CV."""
    n, d = u.shape
    if n < d + 2:
        return {
            "enabled": False,
            "loo_r2": 0.0,
            "loo_spearman": 0.0,
            "length_scales": [],
        }

    def _make_gp(restarts: int) -> GaussianProcessRegressor:
        kernel = ConstantKernel(1.0, (1e-3, 1e2)) * Matern(
            length_scale=np.ones(d),  # type: ignore[arg-type]
            length_scale_bounds=(0.15, 10.0),
            nu=2.5,
        ) + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 2.0))
        return GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=restarts,
            random_state=0,
        )

    preds = np.empty(n, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            gp_i = _make_gp(restarts=0)
            gp_i.fit(u[mask], y[mask])
            preds[i] = float(gp_i.predict(u[i : i + 1])[0])
        gp_full = _make_gp(restarts=1)
        gp_full.fit(u, y)

    var_y = float(np.var(y))
    mse = float(np.mean((y - preds) ** 2))
    loo_r2 = 1.0 - mse / var_y if var_y > 1e-12 else 0.0
    rho_res = spearmanr(y, preds)
    rho_val = float(rho_res.statistic)  # type: ignore[union-attr]
    if math.isnan(rho_val):
        rho_val = 0.0
    # Traverse Constant * Matern + White kernel structure to read Matern length scales.
    ls = np.ones(d, dtype=float)
    k1 = getattr(gp_full.kernel_, "k1", None)
    k1_k2 = getattr(k1, "k2", None)
    if k1_k2 is not None and hasattr(k1_k2, "length_scale"):
        ls = np.atleast_1d(np.asarray(k1_k2.length_scale, dtype=float))
    return {
        "enabled": True,
        "loo_r2": float(loo_r2),
        "loo_spearman": float(rho_val),
        "length_scales": [float(v) for v in ls],
        "kernel": str(gp_full.kernel_),
    }


def fit_response_surface(
    space: ContinuousSpace,
    points: Sequence[DesignPoint],
    records: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit hierarchical N-D Ridge and GP response surfaces on paired diffs vs baseline.

    Each dict in ``records`` provides ``arm`` (point name), ``instance``, ``layout``,
    and ``diff`` (density points gained over baseline ``swap``, positive = better).
    Compares ``main_quad`` and ``main_pair`` Ridge models under nested leave-one-out
    CV and estimates 95% confidence intervals via layout-clustered bootstrap.
    """
    pt_by_name = {p.name: p for p in points}
    d = space.dim
    names = list(space.axis_names)

    by_inst_layout: dict[str, dict[str, dict[str, list[float]]]] = {}
    for rec in records:
        arm = str(rec["arm"])
        if arm not in pt_by_name:
            continue
        inst = str(rec["instance"])
        lay = str(rec["layout"])
        by_inst_layout.setdefault(inst, {}).setdefault(lay, {}).setdefault(
            arm, []
        ).append(float(rec["diff"]))

    ordered_pts = [
        p
        for p in points
        if any(
            p.name in lmap for imap in by_inst_layout.values() for lmap in imap.values()
        )
    ]
    n_pts = len(ordered_pts)
    if n_pts < 3:
        raise ValueError(
            f"need at least 3 evaluated design points to fit surface, got {n_pts}"
        )

    u_mat = np.array([p.unit for p in ordered_pts], dtype=float)
    z_mat = 2.0 * u_mat - 1.0
    x_quad, quad_names = _features_main_quad(z_mat)
    x_pair, pair_names, pairs = _features_main_pair(z_mat)

    def _point_means(
        sampled_layouts: Sequence[dict[str, list[float]]],
    ) -> np.ndarray:
        vals = np.zeros(n_pts, dtype=float)
        for idx, p in enumerate(ordered_pts):
            diffs: list[float] = []
            for lmap in sampled_layouts:
                diffs.extend(lmap.get(p.name, ()))
            vals[idx] = float(np.mean(diffs)) if diffs else 0.0
        return vals

    all_layouts = [lmap for imap in by_inst_layout.values() for lmap in imap.values()]
    y_point = _point_means(all_layouts)

    # 1. Strict nested LOO-CV on both hierarchical RSM families.
    alpha_quad, m_quad, preds_quad, r2_quad, rho_quad = _fit_nested_ridge_loo(
        x_quad, y_point
    )
    alpha_pair, m_pair, preds_pair, r2_pair, rho_pair = _fit_nested_ridge_loo(
        x_pair, y_point
    )

    if r2_pair >= r2_quad:
        active_basis = "main_pair"
        active_model = m_pair
        active_alpha = alpha_pair
        active_preds = preds_pair
        active_r2 = r2_pair
        active_rho = rho_pair
        active_feat_names = pair_names
        active_x = x_pair
    else:
        active_basis = "main_quad"
        active_model = m_quad
        active_alpha = alpha_quad
        active_preds = preds_quad
        active_r2 = r2_quad
        active_rho = rho_quad
        active_feat_names = quad_names
        active_x = x_quad

    # 2. Pure main-effects linear model (small ridge for anchor collinearity).
    lin_model = Ridge(alpha=1e-2, fit_intercept=True).fit(z_mat, y_point)
    # 3. True nested GP LOO-CV surrogate check.
    gp_info = _fit_gp_nested_loo(u_mat, y_point)

    # 4. Layout-clustered stratified bootstrap for main, quad, pairwise, & per-instance.
    rng = np.random.default_rng(seed)
    inst_names = sorted(by_inst_layout)
    inst_layout_lists = {
        inst: list(by_inst_layout[inst].values()) for inst in inst_names
    }
    boot_lin = np.empty((n_boot, d), dtype=float)
    boot_quad = np.empty((n_boot, d), dtype=float)
    boot_pair = np.empty((n_boot, x_pair.shape[1]), dtype=float)
    boot_inst_lin: dict[str, np.ndarray] = {
        inst: np.empty((n_boot, d), dtype=float) for inst in inst_names
    }
    for b in range(n_boot):
        drawn: list[dict[str, list[float]]] = []
        for inst in inst_names:
            llist = inst_layout_lists[inst]
            idxs = rng.integers(0, len(llist), size=len(llist))
            inst_drawn = [llist[int(k)] for k in idxs]
            drawn.extend(inst_drawn)
            yb_inst = _point_means(inst_drawn)
            boot_inst_lin[inst][b] = (
                Ridge(alpha=1e-2, fit_intercept=True).fit(z_mat, yb_inst).coef_
            )
        yb = _point_means(drawn)
        boot_lin[b] = Ridge(alpha=1e-2, fit_intercept=True).fit(z_mat, yb).coef_
        boot_quad[b] = (
            Ridge(alpha=alpha_quad, fit_intercept=True).fit(x_quad, yb).coef_[d:]
        )
        boot_pair[b] = Ridge(alpha=alpha_pair, fit_intercept=True).fit(x_pair, yb).coef_

    m_quad_coef = np.asarray(m_quad.coef_, dtype=float)
    m_pair_coef = np.asarray(m_pair.coef_, dtype=float)
    active_coef = np.asarray(active_model.coef_, dtype=float)

    main_effects: dict[str, dict[str, float]] = {}
    for j, ax_name in enumerate(names):
        lo, hi = np.quantile(boot_lin[:, j], [0.025, 0.975])
        qlo, qhi = np.quantile(boot_quad[:, j], [0.025, 0.975])
        main_effects[ax_name] = {
            "coef": float(lin_model.coef_[j]),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "quad_coef": float(m_quad_coef[d + j]),
            "quad_ci_lo": float(qlo),
            "quad_ci_hi": float(qhi),
        }

    # Per-instance main-effect slopes WITH bootstrap CIs + per-instance RSM models.
    per_instance_main: dict[str, dict[str, dict[str, float]]] = {}
    per_instance_rsm: dict[str, dict[str, Any]] = {}
    for inst in inst_names:
        y_inst = _point_means(inst_layout_lists[inst])
        m_inst = Ridge(alpha=1e-2, fit_intercept=True).fit(z_mat, y_inst)
        per_instance_main[inst] = {}
        for j, ax_name in enumerate(names):
            ilo, ihi = np.quantile(boot_inst_lin[inst][:, j], [0.025, 0.975])
            per_instance_main[inst][ax_name] = {
                "coef": float(m_inst.coef_[j]),
                "ci_lo": float(ilo),
                "ci_hi": float(ihi),
            }
        # Fit a per-instance surface on the active basis for instance regression guards.
        inst_alpha, inst_rsm, _, inst_r2, inst_rho = _fit_nested_ridge_loo(
            active_x, y_inst
        )
        inst_rsm_coef = np.asarray(inst_rsm.coef_, dtype=float)
        per_instance_rsm[inst] = {
            "alpha": float(inst_alpha),
            "intercept": float(inst_rsm.intercept_),
            "coef": [float(v) for v in inst_rsm_coef],
            "loo_r2": float(inst_r2),
            "loo_spearman": float(inst_rho),
        }

    interactions: list[dict[str, Any]] = []
    for k, (i, j) in enumerate(pairs):
        col = d + k
        lo, hi = np.quantile(boot_pair[:, col], [0.025, 0.975])
        interactions.append(
            {
                "axes": [names[i], names[j]],
                "coef": float(m_pair_coef[col]),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "excludes_zero": bool(lo > 0.0 or hi < 0.0),
            }
        )
    interactions.sort(key=lambda item: abs(float(item["coef"])), reverse=True)

    point_table: list[dict[str, Any]] = []
    for idx, p in enumerate(ordered_pts):
        diffs_p: list[float] = []
        per_inst_means: dict[str, float] = {}
        for inst in inst_names:
            idiffs: list[float] = []
            for lmap in inst_layout_lists[inst]:
                idiffs.extend(lmap.get(p.name, ()))
            per_inst_means[inst] = float(np.mean(idiffs)) if idiffs else 0.0
            diffs_p.extend(idiffs)
        arr = np.asarray(diffs_p, dtype=float)
        point_table.append(
            {
                "name": p.name,
                "kind": p.kind,
                "unit": list(p.unit),
                "physical": dict(p.physical),
                "n": len(arr),
                "mean_diff": float(y_point[idx]),
                "median_diff": float(np.median(arr)) if len(arr) else 0.0,
                "per_instance_mean": per_inst_means,
                "wins": int(np.sum(arr > 1e-9)),
                "losses": int(np.sum(arr < -1e-9)),
                "loo_pred": float(active_preds[idx]),
                "in_sample_pred": float(
                    active_model.predict(active_x[idx : idx + 1])[0]
                ),
            }
        )
    point_table.sort(key=lambda r: float(r["mean_diff"]), reverse=True)

    return {
        "dim": d,
        "axis_names": names,
        "n_points": n_pts,
        "n_layouts": len(all_layouts),
        "active_basis": active_basis,
        "rsm_alpha": float(active_alpha),
        "rsm_intercept": float(active_model.intercept_),
        "rsm_coef": [float(v) for v in active_coef],
        "rsm_feature_names": active_feat_names,
        "loo_r2": float(active_r2),
        "loo_spearman": float(active_rho),
        "models": {
            "main_quad": {
                "alpha": float(alpha_quad),
                "loo_r2": float(r2_quad),
                "loo_spearman": float(rho_quad),
            },
            "main_pair": {
                "alpha": float(alpha_pair),
                "loo_r2": float(r2_pair),
                "loo_spearman": float(rho_pair),
            },
        },
        "gp": gp_info,
        "main_effects": main_effects,
        "per_instance_main": per_instance_main,
        "per_instance_rsm": per_instance_rsm,
        "top_interactions": interactions,
        "points": point_table,
    }


def predict_surface_optimum(
    space: ContinuousSpace,
    fit: Mapping[str, Any],
    *,
    grid_n: int = 4096,
    seed: int = 0,
    max_dist_to_data: float = 0.55,
    shirts_min_pred: float = -0.02,
) -> dict[str, Any]:
    """Find the guarded maximum of the fitted response surface over ``[0, 1]^D``.

    Restricts candidates to lie within Euclidean distance ``max_dist_to_data`` of an
    evaluated design point, and when per-instance fits include ``shirts`` (a tight
    benchmark), prefers points whose predicted ``shirts`` diff is >= ``shirts_min_pred``
    density points.
    """
    d = space.dim
    basis = str(fit.get("active_basis", "main_pair"))
    intercept = float(fit["rsm_intercept"])
    coef = np.asarray(fit["rsm_coef"], dtype=float)
    per_inst_rsm: Mapping[str, Any] = fit.get("per_instance_rsm", {})

    data_u = (
        np.array([p["unit"] for p in fit["points"]], dtype=float)
        if fit.get("points")
        else np.empty((0, d), dtype=float)
    )

    def _eval_batch(
        u_arr: np.ndarray, ic: float = intercept, c: np.ndarray = coef
    ) -> np.ndarray:
        # Map unit coordinates [0, 1] to coded [-1, 1] factors used by Ridge models.
        z_arr = 2.0 * u_arr - 1.0
        x_arr = _build_basis(basis, z_arr)
        return ic + x_arr @ c

    def _min_dists(u_arr: np.ndarray) -> np.ndarray:
        if len(data_u) == 0:
            return np.zeros(len(u_arr), dtype=float)
        diffs = u_arr[:, None, :] - data_u[None, :, :]
        return np.linalg.norm(diffs, axis=2).min(axis=1)

    def _pred_inst(u_arr: np.ndarray, inst: str) -> np.ndarray:
        m = per_inst_rsm[inst]
        return _eval_batch(
            u_arr, float(m["intercept"]), np.asarray(m["coef"], dtype=float)
        )

    sampler = qmc.Sobol(d=d, scramble=True, rng=np.random.default_rng(seed))
    m_pow = max(1, math.ceil(math.log2(max(2, grid_n))))
    grid = sampler.random_base2(m_pow)[:grid_n]
    cands = np.vstack([grid, data_u]) if len(data_u) > 0 else grid

    # Trust-region mask.
    dists = _min_dists(cands)
    in_tr = dists <= max_dist_to_data
    if not np.any(in_tr):
        in_tr = np.ones(len(cands), dtype=bool)

    has_shirts = "shirts" in per_inst_rsm
    if has_shirts:
        shirts_pred = _pred_inst(cands, "shirts")
        feasible = in_tr & (shirts_pred >= shirts_min_pred)
        shirts_guard_satisfied = bool(np.any(feasible))
        mask = feasible if shirts_guard_satisfied else in_tr
    else:
        shirts_guard_satisfied = True
        mask = in_tr

    valid_cands = cands[mask]
    preds = _eval_batch(valid_cands)
    top_idx = np.argsort(preds)[-16:][::-1]

    best_u = valid_cands[int(top_idx[0])].copy()
    best_val = float(preds[int(top_idx[0])])
    bounds = [(0.0, 1.0)] * d

    def _penalized_neg(u_vec: np.ndarray) -> float:
        u2 = np.clip(u_vec, 0.0, 1.0).reshape(1, -1)
        val = float(_eval_batch(u2)[0])
        pen = 0.0
        dist_val = float(_min_dists(u2)[0])
        if dist_val > max_dist_to_data:
            pen += 20.0 * (dist_val - max_dist_to_data) ** 2
        if has_shirts and shirts_guard_satisfied:
            sp = float(_pred_inst(u2, "shirts")[0])
            if sp < shirts_min_pred:
                pen += 20.0 * (shirts_min_pred - sp) ** 2
        return -(val - pen)

    for idx in top_idx:
        res = minimize(
            _penalized_neg,
            valid_cands[int(idx)],
            method="L-BFGS-B",
            bounds=bounds,
        )
        cand_u = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
        cand_2d = cand_u.reshape(1, -1)
        if float(_min_dists(cand_2d)[0]) > max_dist_to_data + 1e-6:
            continue
        if (
            has_shirts
            and shirts_guard_satisfied
            and float(_pred_inst(cand_2d, "shirts")[0]) < shirts_min_pred - 1e-6
        ):
            continue
        cand_val = float(_eval_batch(cand_2d)[0])
        if cand_val > best_val:
            best_val = cand_val
            best_u = cand_u

    best_2d = best_u.reshape(1, -1)
    pred_per_inst = {
        inst: float(_pred_inst(best_2d, inst)[0]) for inst in sorted(per_inst_rsm)
    }
    u_tup = tuple(float(v) for v in best_u)
    return {
        "unit": list(u_tup),
        "physical": space.to_physical(u_tup),
        "predicted_diff": float(best_val),
        "predicted_per_instance": pred_per_inst,
        "min_dist_to_data": float(_min_dists(best_2d)[0]),
        "shirts_guard_satisfied": shirts_guard_satisfied,
        "config": space.to_config(u_tup),
    }
