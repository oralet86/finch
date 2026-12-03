"""Run a multi-stage continuous-parameter sweep and confirmation on Sparrow.

Each run starts from a saved layout in a warm-start bank (120 s early or 1,200 s
late) and runs exploration followed by a short compression phase. Stages:
- ``gate``: verify ``sparrow-strategy`` matches ``sparrow-simd`` throughput.
- ``surface``: evaluate 20 continuous 6D strategy points vs baseline ``swap``.
- ``confirm-early`` / ``confirm-late``: retest the chosen candidate on fresh seeds.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry, logs, runner, strategy_suite, surface_space

logger = logging.getLogger(__name__)

STRATEGY_BINARY = runner.STRATEGY_BINARY
PLAIN_BINARY = runner.PLAIN_BINARY
OUTPUT_DIR = runner.REPOSITORY_ROOT / "runs" / "exp-surface1"
INSTANCES = strategy_suite.INSTANCES

# Design size, disjoint seed blocks per stage, and explore/compress seconds.
N_SOBOL = 16
SOBOL_SEED = 42
STAGE1_SEED = 301
STAGE1_EXPLORE = 150
STAGE1_MAX_HOURS = 4.1
CONFIRM_EARLY_SEEDS = (311, 312, 313, 314)
CONFIRM_LATE_SEEDS = (321, 322)
CONFIRM_EXPLORE = 300
COMPRESS = 5

# Minimum LOO-CV fit quality and shirts density-point floor to promote a candidate.
SURFACE_SIGNAL_LOO_R2_MIN = 0.05
SURFACE_SIGNAL_LOO_RHO_MIN = 0.25
SHIRTS_OBSERVED_FLOOR = -0.03


def stage1_jobs(
    binary: Path,
    bank: Mapping[tuple[str, int], Path],
    space: surface_space.ContinuousSpace,
    points: Sequence[surface_space.DesignPoint],
    cfg_dir: Path,
    *,
    seed: int = STAGE1_SEED,
    explore: int = STAGE1_EXPLORE,
    compress: int = COMPRESS,
    tag: str = "s1",
) -> list[runner.Job]:
    """Build Stage 1 jobs pairing baseline ``swap`` and all design points per layout.

    Ordered by layout seed so stopping early preserves complete paired layouts.
    """
    configs: dict[str, dict[str, Any]] = {
        "swap": strategy_suite.default_strategy_config(),
    }
    for pt in points:
        configs[pt.name] = space.to_config(pt.unit)
    cfg_paths = runner.write_configs(cfg_dir, configs)

    layout_seeds = sorted({ls for _, ls in bank})
    inst_names = sorted({inst for inst, _ in bank})
    jobs: list[runner.Job] = []
    for ls in layout_seeds:
        for name in inst_names:
            if (name, ls) not in bank:
                continue
            source = bank[(name, ls)]
            # Convert geometry density fraction [0, 1] to percent to match solver logs.
            start_density = 100.0 * geometry.solution_layout(source).density
            for arm_idx, (arm, cfg_path) in enumerate(cfg_paths.items()):
                key = f"{tag}-{name}-{ls}-s{seed}-a{arm_idx:02d}"
                tags: tuple[tuple[str, object], ...] = (
                    ("instance", name),
                    ("layout", f"{name}-{ls}"),
                    ("layout_seed", ls),
                    ("start_density", start_density),
                    ("arm", arm),
                )
                flags = ("--strategy-config", str(cfg_path.resolve()))
                jobs.append(
                    runner.Job(
                        key, source, seed, explore, compress, binary, tags, flags
                    )
                )
    return jobs


def stage2_jobs(
    binary: Path,
    bank: Mapping[tuple[str, int], Path],
    winner_name: str,
    winner_cfg: Mapping[str, Any],
    cfg_dir: Path,
    seeds: Sequence[int],
    tag: str,
    *,
    explore: int = CONFIRM_EXPLORE,
    compress: int = COMPRESS,
) -> list[runner.Job]:
    """Build seed-ordered Stage 2 confirmation jobs for ``winner_name`` vs swap."""
    arms: dict[str, Mapping[str, Any]] = {
        "swap": strategy_suite.default_strategy_config(),
        winner_name: dict(winner_cfg),
    }
    return strategy_suite.arm_jobs_from_bank(
        binary,
        dict(bank),
        arms,
        cfg_dir,
        seeds,
        explore,
        compress,
        tag,
    )


def estimate_wave_hours(
    jobs: Sequence[runner.Job],
    batch_key: str,
    n_workers: int = len(runner.SHARED_PAIRS),
) -> float:
    """Estimate total wall hours across ``batch_key`` groups with wave rounding."""
    groups: dict[object, list[runner.Job]] = defaultdict(list)
    for job in jobs:
        if batch_key == "seed":
            groups[job.seed].append(job)
        else:
            groups[dict(job.extra).get(batch_key, 0)].append(job)
    return (
        sum(
            runner.estimate_wave_minutes(b, n_workers=n_workers)
            for b in groups.values()
        )
        / 60.0
    )


def run_jobs_by_layout(
    record: str,
    jobs: Sequence[runner.Job],
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Run Stage 1 jobs one layout-seed block at a time before ``deadline``.

    ``deadline`` must be a ``time.monotonic()`` timestamp; stops when less than
    90% of the next block's estimated runtime remains.
    """
    by_ls: dict[int, list[runner.Job]] = defaultdict(list)
    for job in jobs:
        extra_map = dict(job.extra)
        ls = int(extra_map.get("layout_seed", 0))  # type: ignore[arg-type]
        by_ls[ls].append(job)

    collected: list[dict[str, Any]] = []
    for ls in sorted(by_ls):
        batch = by_ls[ls]
        if deadline is not None:
            est_sec = runner.estimate_wave_minutes(batch) * 60.0
            remaining = deadline - time.monotonic()
            if remaining < est_sec * 0.9:
                logger.warning(
                    "%s: stopping before layout_seed %d (%.0f s left < est %.0f s)",
                    record,
                    ls,
                    remaining,
                    est_sec,
                )
                break
        collected.extend(
            runner.run_jobs(record, batch, runner.SHARED_PAIRS, output_root=OUTPUT_DIR)
        )
    return collected


def paired_records_from_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return per-(arm, instance, layout, seed) density-change diffs vs ``swap``.

    Each ``diff`` is ``(arm_density - start_density) - (swap_density - start_density)``
    in density percentage points.
    """
    by_key: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for row in rows:
        by_key[
            (
                str(row["arm"]),
                str(row["instance"]),
                str(row["layout"]),
                int(row["seed"]),
            )
        ] = row

    out: list[dict[str, Any]] = []
    for (arm, inst, layout, seed), row in sorted(by_key.items()):
        if arm == "swap":
            continue
        ctrl = by_key.get(("swap", inst, layout, seed))
        if ctrl is None:
            continue
        arm_change = float(row["density"]) - float(row["start_density"])
        ctrl_change = float(ctrl["density"]) - float(ctrl["start_density"])
        out.append(
            {
                "arm": arm,
                "instance": inst,
                "layout": layout,
                "seed": seed,
                "arm_change": arm_change,
                "ctrl_change": ctrl_change,
                "diff": arm_change - ctrl_change,
            }
        )
    return out


def select_stage2_candidate(
    space: surface_space.ContinuousSpace,
    points: Sequence[surface_space.DesignPoint],
    paired_records: Sequence[Mapping[str, Any]],
    fit: Mapping[str, Any],
) -> dict[str, Any]:
    """Select the Stage 2 candidate from the Stage 1 surface fit or observed rankings.

    Promotes the fitted surrogate optimum when leave-one-out R^2 >= 0.05, Spearman
    rho >= 0.25, and predicted gain over ``swap`` is >= 0.05 density points;
    otherwise selects the best observed point whose mean on ``shirts`` (the tightest
    benchmark) is >= ``SHIRTS_OBSERVED_FLOOR``.
    """
    opt = surface_space.predict_surface_optimum(space, fit)
    loo_r2 = float(fit.get("loo_r2", 0.0))
    loo_rho = float(fit.get("loo_spearman", 0.0))
    signal_ok = (
        loo_r2 >= SURFACE_SIGNAL_LOO_R2_MIN
        and loo_rho >= SURFACE_SIGNAL_LOO_RHO_MIN
        and float(opt["predicted_diff"]) >= 0.05
    )

    pt_by_name = {p.name: p for p in points}
    table = list(fit.get("points", ()))
    if not table:
        agg: dict[str, list[float]] = {}
        for r in paired_records:
            agg.setdefault(str(r["arm"]), []).append(float(r["diff"]))
        table = [
            {
                "name": name,
                "mean_diff": float(np.mean(vals)),
                "per_instance_mean": {},
                "wins": int(sum(v > 1e-9 for v in vals)),
                "losses": int(sum(v < -1e-9 for v in vals)),
            }
            for name, vals in agg.items()
            if name in pt_by_name
        ]

    def _shirts_ok(row: Mapping[str, Any]) -> bool:
        pim = row.get("per_instance_mean") or {}
        if "shirts" not in pim:
            return True
        return float(pim["shirts"]) >= SHIRTS_OBSERVED_FLOOR

    safe_winning = [
        row
        for row in table
        if int(row["wins"]) > int(row["losses"]) and _shirts_ok(row)
    ]
    winning = [row for row in table if int(row["wins"]) > int(row["losses"])]
    pool = safe_winning or winning or table
    pool.sort(key=lambda r: float(r["mean_diff"]), reverse=True)
    obs_best = pool[0]
    obs_pt = pt_by_name[str(obs_best["name"])]

    if signal_ok:
        u_opt = tuple(float(v) for v in opt["unit"])
        dist_to_obs = float(np.linalg.norm(np.asarray(u_opt) - np.asarray(obs_pt.unit)))
        return {
            "name": "surface_opt",
            "source": "surface_opt",
            "surface_signal_passed": True,
            "loo_r2": loo_r2,
            "loo_spearman": loo_rho,
            "unit": list(u_opt),
            "physical": dict(opt["physical"]),
            "predicted_diff": float(opt["predicted_diff"]),
            "predicted_per_instance": dict(opt.get("predicted_per_instance", {})),
            "shirts_guard_satisfied": bool(opt.get("shirts_guard_satisfied", True)),
            "min_dist_to_data": float(opt.get("min_dist_to_data", 0.0)),
            "config": dict(opt["config"]),
            "observed_best_name": obs_pt.name,
            "observed_best_mean": float(obs_best["mean_diff"]),
            "dist_to_observed_best": dist_to_obs,
        }
    return {
        "name": "observed_best",
        "source": "observed_best",
        "surface_signal_passed": False,
        "loo_r2": loo_r2,
        "loo_spearman": loo_rho,
        "unit": list(obs_pt.unit),
        "physical": dict(obs_pt.physical),
        "predicted_diff": float(obs_best["mean_diff"]),
        "predicted_per_instance": dict(obs_best.get("per_instance_mean", {})),
        "shirts_guard_satisfied": _shirts_ok(obs_best),
        "min_dist_to_data": 0.0,
        "config": space.to_config(obs_pt.unit),
        "observed_best_name": obs_pt.name,
        "observed_best_mean": float(obs_best["mean_diff"]),
        "dist_to_observed_best": 0.0,
    }


def _attribution_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute paired contrasts among the 4 diagnostic anchor configs and ``swap``."""
    tagged = [
        {**r, "change": float(r["density"]) - float(r["start_density"])} for r in rows
    ]
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tagged:
        by_arm[str(r["arm"])].append(r)

    pairs = [
        ("anchor_ghost_squeeze", "swap"),
        ("anchor_solid_squeeze", "swap"),
        ("anchor_ghost_squeeze", "anchor_solid_squeeze"),
        ("anchor_soft_cluster", "swap"),
        ("anchor_center", "swap"),
    ]
    out: dict[str, Any] = {}
    for arm, ctrl in pairs:
        if arm not in by_arm or ctrl not in by_arm:
            continue
        out[f"{arm}_minus_{ctrl}"] = strategy_suite.stratified_paired_summary(
            by_arm[arm],
            by_arm[ctrl],
            np.random.default_rng(0),
            stratify_by_instance=True,
        )
    return out


def run_gate(trial: bool) -> dict[str, Any]:
    """Run throughput parity check comparing plain Sparrow vs default strategy."""
    return runner.run_speed_gate(
        record="surface1-gate-trial" if trial else "surface1-gate",
        default_config=strategy_suite.default_strategy_config(),
        instances=strategy_suite.GATE_INSTANCES,
        seeds=(301, 302) if trial else (301, 302, 303, 304),
        explore=15 if trial else strategy_suite.GATE_EXPLORE,
        compress=strategy_suite.GATE_COMPRESS,
        speed_parity_limit=strategy_suite.SPEED_PARITY_LIMIT,
        trial=trial,
        output_root=OUTPUT_DIR,
    )


def run_surface(trial: bool, deadline: float | None = None) -> dict[str, Any]:
    """Run Stage 1: evaluate 4 anchor points, 16 Sobol points, and baseline ``swap``."""
    record = "surface1-s1-trial" if trial else "surface1-s1"
    cfg_dir = OUTPUT_DIR / f"{record}-configs"
    space = surface_space.default_surface_space()
    anchors = surface_space.default_anchors(space)
    if trial:
        points = space.sample_design(n_sobol=2, seed=SOBOL_SEED, anchors=anchors)
        bank = strategy_suite._bank(120, trial=True, names=("gardeyn4", "swim"))
        explore = 20
        compress = 2
    else:
        points = space.sample_design(n_sobol=N_SOBOL, seed=SOBOL_SEED, anchors=anchors)
        bank = strategy_suite._bank(120, trial=False, names=INSTANCES)
        explore = STAGE1_EXPLORE
        compress = COMPRESS

    jobs = stage1_jobs(
        STRATEGY_BINARY,
        bank,
        space,
        points,
        cfg_dir,
        seed=STAGE1_SEED,
        explore=explore,
        compress=compress,
        tag="s1",
    )
    rows = run_jobs_by_layout(record, jobs, deadline=deadline)
    verify = geometry.verify_solutions(
        rows, repo_root=runner.REPOSITORY_ROOT, record=record
    )
    paired = paired_records_from_rows(rows)
    fit = surface_space.fit_response_surface(
        space,
        points,
        paired,
        n_boot=100 if trial else 600,
        seed=0,
    )
    choice = select_stage2_candidate(space, points, paired, fit)
    attribution = _attribution_summary(rows)
    kicks = logs.warm_kick_diagnostics(record, rows, output_root=OUTPUT_DIR)

    summary = {
        "record": record,
        "runs": len(rows),
        "scheduled_runs": len(jobs),
        "verify": verify,
        "fit": fit,
        "choice": choice,
        "attribution": attribution,
        "kicks": kicks,
    }
    (OUTPUT_DIR / f"{record}.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8"
    )
    return summary


def run_confirm(
    choice: Mapping[str, Any],
    *,
    stage: int,
    trial: bool,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run Stage 2: confirm the Stage 1 winner vs ``swap`` on fresh seeds."""
    suffix = "early" if stage == 120 else "late"
    record = (
        f"surface1-confirm-{suffix}-trial" if trial else f"surface1-confirm-{suffix}"
    )
    cfg_dir = OUTPUT_DIR / f"{record}-configs"
    winner_name = str(choice["name"])
    winner_cfg = dict(choice["config"])
    if trial:
        # Load the requested stage bank (120 s or 1200 s) so trial mode exercises both.
        bank = strategy_suite._bank(stage, trial=True, names=("gardeyn4", "swim"))
        seeds: Sequence[int] = (311,) if stage == 120 else (321,)
        explore = 20
        compress = 2
        reads: tuple[int, ...] = (10, 20)
    else:
        bank = strategy_suite._bank(stage, trial=False, names=INSTANCES)
        seeds = CONFIRM_EARLY_SEEDS if stage == 120 else CONFIRM_LATE_SEEDS
        explore = CONFIRM_EXPLORE
        compress = COMPRESS
        reads = (60, 120, 180, 300)

    jobs = stage2_jobs(
        STRATEGY_BINARY,
        bank,
        winner_name,
        winner_cfg,
        cfg_dir,
        seeds,
        f"s2{suffix[0]}",
        explore=explore,
        compress=compress,
    )
    rows = strategy_suite.run_jobs_by_seed(
        record, jobs, deadline=deadline, output_root=OUTPUT_DIR
    )
    summary = strategy_suite.analyze_stage(
        record, rows, reads=reads, control="swap", decide=False, output_root=OUTPUT_DIR
    )
    summary["stage"] = stage
    summary["winner"] = {
        "name": winner_name,
        "source": choice["source"],
        "unit": choice["unit"],
        "physical": choice["physical"],
    }
    (OUTPUT_DIR / f"{record}.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8"
    )
    return summary


def run_overnight(trial: bool, budget_hours: float = 8.0) -> dict[str, Any]:
    start = time.monotonic()
    deadline = None if trial else start + budget_hours * 3600.0
    s1_deadline = (
        None
        if trial
        else min(start + STAGE1_MAX_HOURS * 3600.0, start + budget_hours * 3600.0)
    )
    out: dict[str, Any] = {}

    gate = run_gate(trial=trial)
    out["gate"] = gate

    s1 = run_surface(trial=trial, deadline=s1_deadline)
    out["surface"] = s1
    choice = s1["choice"]

    out["confirm_early"] = run_confirm(
        choice, stage=120, trial=trial, deadline=deadline
    )
    if deadline is None or time.monotonic() < deadline - 600:
        out["confirm_late"] = run_confirm(
            choice, stage=1200, trial=trial, deadline=deadline
        )
    out["elapsed_hours"] = round((time.monotonic() - start) / 3600.0, 3)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description="Run continuous surface sweep stages.")
    parser.add_argument(
        "stage",
        choices=("gate", "surface", "confirm-early", "confirm-late", "overnight"),
    )
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--budget-hours", type=float, default=8.0)
    args = parser.parse_args(argv)

    if args.stage == "gate":
        result = run_gate(trial=args.trial)
    elif args.stage == "surface":
        result = run_surface(trial=args.trial)
    elif args.stage in ("confirm-early", "confirm-late"):
        s1_rec = "surface1-s1-trial" if args.trial else "surface1-s1"
        s1_summary = json.loads(
            (OUTPUT_DIR / f"{s1_rec}.json").read_text(encoding="utf-8")
        )
        stage_num = 120 if args.stage == "confirm-early" else 1200
        result = run_confirm(s1_summary["choice"], stage=stage_num, trial=args.trial)
    else:
        result = run_overnight(trial=args.trial, budget_hours=args.budget_hours)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
