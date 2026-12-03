"""Screen and confirm discrete soft-perturbation strategies for Sparrow.

Invokes Sparrow via ``--strategy-config <json>``. When overlap repair stalls,
baseline ``swap`` swaps two large pieces, while soft-kick arms temporarily reduce
overlap penalties ("softness") on targeted pieces and harden them back to solid.
Runs start from saved 120 s (early) or 1,200 s (late) layouts.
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

from . import geometry, logs, runner
from .runner import (
    OUTPUT,
    REPOSITORY_ROOT,
    SHARED_PAIRS,
    STRATEGY_BINARY,
    Bank,
    Job,
    run_jobs,
    write_configs,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = REPOSITORY_ROOT / "runs" / "exp-softv2"

INSTANCES: tuple[str, ...] = ("gardeyn4", "shirts", "swim")
GATE_INSTANCES: tuple[str, ...] = ("swim", "gardeyn4")
ABLATE_INSTANCES: tuple[str, ...] = ("gardeyn4", "swim")

# Disjoint seed blocks per stage and phase time budgets in seconds.
SCREEN_SEEDS: tuple[int, ...] = (201, 202, 203)
CONFIRM_EARLY_SEEDS: tuple[int, ...] = (211, 212, 213, 214)
CONFIRM_LATE_SEEDS: tuple[int, ...] = (221, 222)
ABLATE_SEEDS: tuple[int, ...] = (231, 232, 233)

SCREEN_EXPLORE = 180
CONFIRM_EXPLORE = 300
COMPRESS = 5
GATE_EXPLORE = 60
GATE_COMPRESS = 2
SPEED_PARITY_LIMIT = 0.02

# Stage 1 -> Stage 2A promotion thresholds in density percentage points (0-100).
LEAD_POOLED_THRESHOLD = 0.10
LEAD_SINGLE_INSTANCE_THRESHOLD = 0.25
LEAD_SINGLE_INSTANCE_POOLED_FLOOR = 0.02

# Re-exported geometry tolerances for downstream suites.
MAX_OVERLAP_TOL = geometry.MAX_OVERLAP_TOL
DENSITY_PARITY_TOL = geometry.DENSITY_PARITY_TOL


def default_strategy_config() -> dict[str, Any]:
    """Return the baseline solver strategy JSON matching unmodified Sparrow."""
    return {
        "target_selector": {"type": "random_large", "pieces": 1, "piece_seed": None},
        "kick_operator": {"type": "default_swap"},
        "soft_eval": {
            "mode": "standard",
            "harden_mode": "standard",
            "pair_rule": "min",
        },
        "candidate_policy": {"type": "colliding_only"},
        "weight_policy": {"type": "carry"},
        "pool_policy": {"type": "normal_best", "stddev": 0.25},
        "kick_controller": {
            "type": "fixed",
            "level": 0.01,
            "squeeze_delta": 0.01,
            "kick_share": 1.0,
        },
        "sample_budget": {"type": "fixed", "scale": 1.0},
        "start_excursion": {"enabled": False},
    }


def screen_arm_configs() -> dict[str, dict[str, Any]]:
    """Return the 6 Stage 1 strategy dicts: baseline ``swap`` plus 5 soft-kick arms.

    All 6 arms fix the failure-pool policy and per-move sample budget identically so
    comparisons isolate the kick and softness mechanism.
    """
    base_pool = {"type": "normal_best", "stddev": 0.25}
    base_budget = {"type": "fixed", "scale": 1.0}

    def fixed_ctrl(level: float, delta: float = 0.01) -> dict[str, Any]:
        return {
            "type": "fixed",
            "level": level,
            "squeeze_delta": delta,
            "kick_share": 1.0,
        }

    cluster_op = {
        "type": "cluster_soft_relax",
        "soft_iters": 25,
        "jitter_ratio": 0.05,
        "ramp_steps": 3,
        "ramp_iters": 15,
    }
    cluster_eval = {
        "mode": "soft_clear",
        "harden_mode": "soft_clear",
        "pair_rule": "mutual_cluster",
    }
    squeeze_eval = {
        "mode": "ghost_filter",
        "harden_mode": "soft_clear",
        "pair_rule": "min",
    }
    return {
        "swap": default_strategy_config(),
        "squeeze": {
            "target_selector": {"type": "largest_blocker", "pieces": 2},
            "kick_operator": {
                "type": "soft_squeeze_rebound",
                "proportional_to_area": False,
                "area_scale": 0.5,
                "max_squeeze_delta": 0.03,
                "frozen": True,
                "soft_iters": 25,
                "ramp_steps": 3,
                "ramp_iters": 15,
            },
            "soft_eval": squeeze_eval,
            "candidate_policy": {"type": "colliding_unfrozen"},
            "weight_policy": {"type": "reset_on_harden"},
            "pool_policy": base_pool,
            "kick_controller": fixed_ctrl(0.01, 0.015),
            "sample_budget": base_budget,
        },
        "soft_swap": {
            # Target the most-colliding piece; soft_swap pairs it with a large piece.
            "target_selector": {"type": "chronic_blocker", "pieces": 1},
            "kick_operator": {
                "type": "soft_swap",
                "soft_iters": 20,
                "ramp_steps": 3,
                "ramp_iters": 15,
            },
            "soft_eval": {
                "mode": "soft_clear",
                "harden_mode": "soft_clear",
                "pair_rule": "min",
            },
            "candidate_policy": {"type": "colliding_unfrozen"},
            "weight_policy": {"type": "reset_on_harden"},
            "pool_policy": base_pool,
            "kick_controller": fixed_ctrl(0.05),
            "sample_budget": base_budget,
        },
        "soft_relocate": {
            "target_selector": {"type": "largest_blocker", "pieces": 1},
            "kick_operator": {
                "type": "soft_relocate",
                "soft_iters": 20,
                "ramp_steps": 3,
                "ramp_iters": 15,
            },
            "soft_eval": {
                "mode": "soft_clear",
                "harden_mode": "soft_clear",
                "pair_rule": "min",
            },
            "candidate_policy": {"type": "colliding_unfrozen"},
            "weight_policy": {"type": "reset_on_harden"},
            "pool_policy": base_pool,
            "kick_controller": fixed_ctrl(0.05),
            "sample_budget": base_budget,
        },
        "cluster": {
            "target_selector": {"type": "jam_cluster", "pieces": 4},
            "kick_operator": cluster_op,
            "soft_eval": cluster_eval,
            # Skip frozen pieces and solid neighbors that have zero overlap loss.
            "candidate_policy": {"type": "colliding_unfrozen"},
            "weight_policy": {"type": "reset_each_step"},
            "pool_policy": base_pool,
            "kick_controller": fixed_ctrl(0.05),
            "sample_budget": base_budget,
        },
        "mix_escalate": {
            "target_selector": {"type": "largest_blocker", "pieces": 2},
            "kick_operator": {
                "type": "mix",
                "local": cluster_op,
                "large": {
                    "type": "soft_squeeze_rebound",
                    "proportional_to_area": False,
                    "area_scale": 0.5,
                    "max_squeeze_delta": 0.03,
                    "frozen": True,
                    "soft_iters": 25,
                    "ramp_steps": 3,
                    "ramp_iters": 15,
                },
                "local_selector": {"type": "jam_cluster", "pieces": 4},
                "large_selector": {"type": "largest_blocker", "pieces": 2},
                "local_eval": cluster_eval,
                "large_eval": squeeze_eval,
                "local_candidates": {"type": "colliding_unfrozen"},
                "large_candidates": {"type": "colliding_unfrozen"},
                "large_share": 0.0,
            },
            "soft_eval": squeeze_eval,
            "candidate_policy": {"type": "colliding_unfrozen"},
            "weight_policy": {"type": "reset_on_harden"},
            "pool_policy": base_pool,
            "kick_controller": {
                "type": "escalating_strength",
                # Lower level means softer overlap penalty (stronger perturbation).
                "base_level": 0.05,
                "escalated_level": 0.01,
                "base_squeeze_delta": 0.01,
                "escalated_squeeze_delta": 0.025,
                "escalate_after": 3,
                "kick_share": 1.0,
            },
            "sample_budget": base_budget,
        },
    }


def ablate_arm_configs(base_arm: str = "squeeze") -> dict[str, dict[str, Any]]:
    """Build 5 one-factor ablation configs around ``base_arm`` against ``swap``.

    Varies soft overlap evaluation mode (``ghost_filter``, ``soft_clear``,
    ``weighted_only``) and target selection (targeted vs ``random_large``).
    """
    arms = screen_arm_configs()
    # Compound arms cannot be cleanly single-factor ablated, so fall back to squeeze.
    if base_arm not in ("squeeze", "soft_swap", "soft_relocate"):
        base_arm = "squeeze"
    base = arms[base_arm]
    pieces = int(base["target_selector"].get("pieces", 1))
    return {
        "swap": arms["swap"],
        f"{base_arm}_ghost_targeted": {
            **base,
            "soft_eval": {
                "mode": "ghost_filter",
                "harden_mode": "soft_clear",
                "pair_rule": "min",
            },
        },
        f"{base_arm}_softclear_targeted": {
            **base,
            "soft_eval": {
                "mode": "soft_clear",
                "harden_mode": "soft_clear",
                "pair_rule": "min",
            },
        },
        f"{base_arm}_weighted_targeted": {
            **base,
            "soft_eval": {
                "mode": "weighted_only",
                "harden_mode": "weighted_only",
                "pair_rule": "min",
            },
        },
        f"{base_arm}_ghost_random": {
            **base,
            "soft_eval": {
                "mode": "ghost_filter",
                "harden_mode": "soft_clear",
                "pair_rule": "min",
            },
            "target_selector": {
                "type": "random_large",
                "pieces": pieces,
                "piece_seed": None,
            },
        },
    }


def gate_jobs(
    plain_binary: Path,
    strategy_binary: Path,
    config_dir: Path,
    names: Sequence[str] = GATE_INSTANCES,
    seeds: Sequence[int] = (1, 2, 3, 4),
    explore: int = GATE_EXPLORE,
    compress: int = GATE_COMPRESS,
) -> list[Job]:
    """Build paired throughput-check jobs comparing plain vs default strategy binary."""
    return runner.gate_jobs(
        plain_binary,
        strategy_binary,
        config_dir,
        default_strategy_config(),
        names,
        seeds,
        explore,
        compress,
    )


def arm_jobs_from_bank(
    binary: Path,
    bank: Bank,
    configs: Mapping[str, Mapping[str, Any]],
    config_dir: Path,
    seeds: Sequence[int],
    explore: int,
    compress: int,
    prefix: str,
) -> list[Job]:
    """Build seed-ordered paired jobs from saved warm-start layouts in ``bank``.

    Ordered seed-by-seed so early stopping keeps complete paired runs on every layout.
    """
    cfg_paths = write_configs(config_dir, configs)
    jobs: list[Job] = []
    for seed in seeds:
        for (name, layout_seed), source in sorted(bank.items()):
            # Convert geometry density fraction [0, 1] to percent to match solver logs.
            start_density = 100.0 * geometry.solution_layout(source).density
            for arm_idx, (arm, cfg_path) in enumerate(cfg_paths.items()):
                key = f"{prefix}-{name}-{layout_seed}-s{seed}-a{arm_idx}"
                tags: tuple[tuple[str, object], ...] = (
                    ("instance", name),
                    ("layout", f"{name}-{layout_seed}"),
                    ("layout_seed", layout_seed),
                    ("start_density", start_density),
                    ("arm", arm),
                )
                flags = ("--strategy-config", str(cfg_path.resolve()))
                jobs.append(
                    Job(key, source, seed, explore, compress, binary, tags, flags)
                )
    return jobs


def run_jobs_by_seed(
    record: str,
    jobs: Sequence[Job],
    deadline: float | None = None,
    *,
    output_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Run seed-ordered jobs one seed batch at a time before monotonic ``deadline``."""
    by_seed: dict[int, list[Job]] = defaultdict(list)
    for job in jobs:
        by_seed[job.seed].append(job)

    collected: list[dict[str, Any]] = []
    for seed in sorted(by_seed):
        batch = by_seed[seed]
        if deadline is not None:
            est_sec = sum(j.explore + j.compress for j in batch) / len(SHARED_PAIRS)
            remaining = deadline - time.monotonic()
            if remaining < est_sec * 0.9:
                logger.warning(
                    "%s: stopping before seed %d (%.0f s left < est %.0f s)",
                    record,
                    seed,
                    remaining,
                    est_sec,
                )
                break
        collected.extend(run_jobs(record, batch, SHARED_PAIRS, output_root=output_root))
    return collected


def stratified_paired_summary(
    arm: Sequence[dict[str, Any]],
    control: Sequence[dict[str, Any]],
    rng: np.random.Generator,
    draws: int = 2000,
    stratify_by_instance: bool = False,
) -> dict[str, float]:
    """Two-stage layout-first cluster bootstrap for paired warm-start density changes.

    Resamples layouts with replacement (stratified by instance when pooled), then
    resamples paired seed diffs within each drawn layout to produce 95% CIs on both
    mean density difference and jump-rate difference (share exceeding ``logs.JUMP``).
    """
    ctrl_by_key = {(str(r["layout"]), int(r["seed"])): r for r in control}
    by_inst_layout: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    diffs: list[float] = []
    arm_vals: list[float] = []
    ctrl_vals: list[float] = []
    for row in arm:
        key = (str(row["layout"]), int(row["seed"]))
        c = ctrl_by_key[key]
        av, cv = float(row["change"]), float(c["change"])
        diffs.append(av - cv)
        arm_vals.append(av)
        ctrl_vals.append(cv)
        inst = str(row["instance"]) if stratify_by_instance else "_all"
        by_inst_layout[inst][str(row["layout"])].append((av, cv))

    total_layouts = sum(len(v) for v in by_inst_layout.values())
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))
    arm_jr = logs.jump_rate(arm_vals, logs.JUMP)
    ctrl_jr = logs.jump_rate(ctrl_vals, logs.JUMP)
    jr_diff = arm_jr - ctrl_jr

    can_bootstrap = all(len(v) >= 2 for v in by_inst_layout.values())
    if can_bootstrap:
        strata = [
            [np.array(pairs, dtype=float) for pairs in layouts.values()]
            for layouts in by_inst_layout.values()
        ]
        boot_mean = np.empty(draws, dtype=float)
        boot_jr = np.empty(draws, dtype=float)
        for i in range(draws):
            sampled_a: list[np.ndarray] = []
            sampled_c: list[np.ndarray] = []
            for layouts in strata:
                l_idx = rng.integers(0, len(layouts), size=len(layouts))
                for idx in l_idx:
                    arr = layouts[int(idx)]
                    s_idx = rng.integers(0, len(arr), size=len(arr))
                    picked = arr[s_idx]
                    sampled_a.append(picked[:, 0])
                    sampled_c.append(picked[:, 1])
            aa = np.concatenate(sampled_a)
            cc = np.concatenate(sampled_c)
            boot_mean[i] = float(np.mean(aa - cc))
            boot_jr[i] = float(np.mean(aa > logs.JUMP) - np.mean(cc > logs.JUMP))
        low, high = (float(x) for x in np.percentile(boot_mean, [2.5, 97.5]))
        jr_low, jr_high = (float(x) for x in np.percentile(boot_jr, [2.5, 97.5]))
    else:
        low = high = jr_low = jr_high = float("nan")

    return {
        "pairs": float(len(diffs)),
        "layouts": float(total_layouts),
        "mean_difference": mean_diff,
        "median_difference": median_diff,
        "low": low,
        "high": high,
        "wins": float(sum(d > 1e-9 for d in diffs)),
        "losses": float(sum(d < -1e-9 for d in diffs)),
        "arm_mean": float(np.mean(arm_vals)),
        "control_mean": float(np.mean(ctrl_vals)),
        "arm_jump_rate": arm_jr,
        "control_jump_rate": ctrl_jr,
        "jump_rate_diff": jr_diff,
        "jump_rate_low": jr_low,
        "jump_rate_high": jr_high,
    }


kick_split_summary = logs.kick_split_summary


def select_stage2_branch(
    screen_summary: Mapping[str, Any],
    control: str = "swap",
    pooled_bar: float = LEAD_POOLED_THRESHOLD,
    instance_bar: float = LEAD_SINGLE_INSTANCE_THRESHOLD,
    instance_pooled_floor: float = LEAD_SINGLE_INSTANCE_POOLED_FLOOR,
) -> dict[str, Any]:
    """Route Stage 2 to ``confirm`` or ``ablate`` from Stage 1 density-point diffs.

    An arm qualifies for ``confirm`` when ``wins > losses`` and either its pooled
    mean diff >= ``pooled_bar`` or its best single-instance mean diff >=
    ``instance_bar`` with pooled mean diff >= ``instance_pooled_floor``.
    """
    pooled_final = screen_summary["pooled"]["final"]
    instances = [
        k for k in screen_summary if k not in ("pooled", "kicks", "decision", "meta")
    ]
    candidates: list[tuple[bool, float, str]] = []
    for key, stats_obj in pooled_final.items():
        if not key.endswith(f" - {control}"):
            continue
        arm = key[: -(len(control) + 3)]
        pooled_diff = float(stats_obj["mean_difference"])
        wins = float(stats_obj.get("wins", 1.0))
        losses = float(stats_obj.get("losses", 0.0))
        max_inst_diff = max(
            float(screen_summary[inst]["final"][key]["mean_difference"])
            for inst in instances
        )
        qualifies = (wins > losses) and (
            (pooled_diff >= pooled_bar)
            or (max_inst_diff >= instance_bar and pooled_diff >= instance_pooled_floor)
        )
        candidates.append((qualifies, pooled_diff, arm))

    if not candidates:
        raise ValueError("no arm comparisons found in screen summary")
    candidates.sort(reverse=True)
    best_qualifies, best_diff, best_arm = candidates[0]
    branch = "confirm" if best_qualifies else "ablate"
    return {
        "branch": branch,
        "winner": best_arm,
        "pooled_final_diff": best_diff,
        "ranked": [
            {"arm": arm, "pooled_final_diff": diff, "qualifies": ok}
            for ok, diff, arm in candidates
        ],
    }


def _log_text(record: str, key: str, *, output_root: Path | None = None) -> str:
    return logs.log_text(record, key, output_root=output_root)


def _verify_solutions(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    return geometry.verify_solutions(rows, repo_root=REPOSITORY_ROOT)


def analyze_stage(
    record: str,
    rows: Sequence[dict[str, Any]],
    reads: Sequence[int],
    control: str = "swap",
    decide: bool = False,
    *,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Verify solutions, compute paired trajectories, and aggregate kick stats."""
    root = OUTPUT if output_root is None else output_root
    meta = _verify_solutions(rows)
    texts = {
        str(r["key"]): logs.log_text(record, str(r["key"]), output_root=root)
        for r in rows
    }
    starts = {str(r["key"]): float(r["start_density"]) for r in rows}
    arms = sorted({str(r["arm"]) for r in rows})
    non_control = [a for a in arms if a != control]

    views: dict[str, dict[str, float]] = {
        f"explore {sec} s": {
            key: logs.explore_gain(text, starts[key], sec)
            for key, text in texts.items()
        }
        for sec in reads
    }
    views["final"] = {
        str(r["key"]): float(r["density"]) - starts[str(r["key"])] for r in rows
    }

    result: dict[str, Any] = {"meta": meta}
    scopes = (*sorted({str(r["instance"]) for r in rows}), "pooled")
    for scope in scopes:
        mine = [r for r in rows if scope in ("pooled", r["instance"])]
        result[scope] = {}
        for view, change_map in views.items():
            tagged = [{**r, "change": change_map[str(r["key"])]} for r in mine]
            by_arm = {a: [r for r in tagged if r["arm"] == a] for a in arms}
            table: dict[str, Any] = {}
            for arm, group in by_arm.items():
                vals = [float(r["change"]) for r in group]
                table[arm] = {
                    "runs": len(group),
                    "mean": float(np.mean(vals)),
                    "median": float(np.median(vals)),
                    "p10": float(np.percentile(vals, 10)),
                    "p90": float(np.percentile(vals, 90)),
                    "share_any_gain": logs.jump_rate(vals, 0.01),
                    "share_above_0.1": logs.jump_rate(vals, 0.1),
                    "jump_rate": logs.jump_rate(vals, logs.JUMP),
                    "evals_per_second_m": float(
                        np.mean([float(r["evals_per_second"]) / 1e6 for r in group])
                    ),
                }
            for arm in non_control:
                table[f"{arm} - {control}"] = stratified_paired_summary(
                    by_arm[arm],
                    by_arm[control],
                    np.random.default_rng(0),
                    stratify_by_instance=(scope == "pooled"),
                )
            result[scope][view] = table

    result["kicks"] = logs.warm_kick_diagnostics(
        record, rows, output_root=root, texts=texts
    )

    if decide:
        result["decision"] = select_stage2_branch(result, control=control)

    (root / f"{record}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def _bank(stage: int, trial: bool, names: Sequence[str] = INSTANCES) -> Bank:
    full = runner.bank_layouts(stage, 5)
    if trial:
        # Two layouts per instance exercises the stratified bootstrap CI in trial runs.
        return {
            (name, ls): full[(name, ls)]
            for name in ("gardeyn4", "swim")
            for ls in (1, 2)
            if (name, ls) in full
        }
    return {k: v for k, v in full.items() if k[0] in names}


def run_gate(trial: bool) -> dict[str, Any]:
    """Run Stage 0 throughput parity check (plain Sparrow vs default strategy)."""
    return runner.run_speed_gate(
        record="softv2-gate-trial" if trial else "softv2-gate",
        default_config=default_strategy_config(),
        instances=GATE_INSTANCES,
        seeds=(1, 2) if trial else (1, 2, 3, 4),
        explore=15 if trial else GATE_EXPLORE,
        compress=GATE_COMPRESS,
        speed_parity_limit=SPEED_PARITY_LIMIT,
        trial=trial,
        output_root=OUTPUT_DIR,
    )


def run_screen(trial: bool, deadline: float | None = None) -> dict[str, Any]:
    """Run Stage 1 mechanism screen across 6 arms on saved 120 s warm-start layouts."""
    record = "softv2-screen-trial" if trial else "softv2-screen"
    bank = _bank(120, trial, INSTANCES)
    seeds = (201,) if trial else SCREEN_SEEDS
    explore = 20 if trial else SCREEN_EXPLORE
    compress = 2 if trial else COMPRESS
    reads = (10, 20) if trial else (60, 120, 180)
    jobs = arm_jobs_from_bank(
        STRATEGY_BINARY,
        bank,
        screen_arm_configs(),
        OUTPUT_DIR / f"{record}-configs",
        seeds,
        explore,
        compress,
        "s1",
    )
    rows = run_jobs_by_seed(record, jobs, deadline=deadline, output_root=OUTPUT_DIR)
    summary = analyze_stage(
        record, rows, reads=reads, control="swap", decide=True, output_root=OUTPUT_DIR
    )
    logger.info("Stage 1 decision: %s", json.dumps(summary["decision"]))
    return summary


def run_confirm(
    trial: bool, winner: str | None = None, deadline: float | None = None
) -> dict[str, Any]:
    """Run Stage 2A: retest the Stage 1 winner vs ``swap`` on fresh seeds."""
    if winner is None:
        src = OUTPUT_DIR / (
            "softv2-screen-trial.json" if trial else "softv2-screen.json"
        )
        winner = str(json.loads(src.read_text(encoding="utf-8"))["decision"]["winner"])
    all_cfgs = screen_arm_configs()
    if winner not in all_cfgs or winner == "swap":
        raise ValueError(f"invalid Stage 2A winner arm: {winner!r}")
    pair_cfgs = {"swap": all_cfgs["swap"], winner: all_cfgs[winner]}

    out: dict[str, Any] = {"winner": winner}
    for label, stage, seeds in (
        ("early", 120, (211,) if trial else CONFIRM_EARLY_SEEDS),
        ("late", 1200, (221,) if trial else CONFIRM_LATE_SEEDS),
    ):
        record = f"softv2-confirm-{label}-trial" if trial else f"softv2-confirm-{label}"
        bank = _bank(stage, trial, INSTANCES)
        explore = 20 if trial else CONFIRM_EXPLORE
        compress = 2 if trial else COMPRESS
        reads = (10, 20) if trial else (60, 120, 180, 300)
        jobs = arm_jobs_from_bank(
            STRATEGY_BINARY,
            bank,
            pair_cfgs,
            OUTPUT_DIR / f"{record}-configs",
            seeds,
            explore,
            compress,
            f"s2a-{label}",
        )
        rows = run_jobs_by_seed(record, jobs, deadline=deadline, output_root=OUTPUT_DIR)
        if rows:
            out[label] = analyze_stage(
                record,
                rows,
                reads=reads,
                control="swap",
                decide=False,
                output_root=OUTPUT_DIR,
            )
    return out


def run_ablate(
    trial: bool, base_arm: str | None = None, deadline: float | None = None
) -> dict[str, Any]:
    """Run Stage 2B: one-factor ablation around ``base_arm`` on saved 120 s layouts."""
    if base_arm is None:
        src = OUTPUT_DIR / (
            "softv2-screen-trial.json" if trial else "softv2-screen.json"
        )
        if src.is_file():
            base_arm = str(
                json.loads(src.read_text(encoding="utf-8"))["decision"]["winner"]
            )
        else:
            base_arm = "squeeze"
    record = "softv2-ablate-trial" if trial else "softv2-ablate"
    bank = _bank(120, trial, ABLATE_INSTANCES)
    seeds = (231,) if trial else ABLATE_SEEDS
    explore = 20 if trial else SCREEN_EXPLORE
    compress = 2 if trial else COMPRESS
    reads = (10, 20) if trial else (60, 120, 180)
    jobs = arm_jobs_from_bank(
        STRATEGY_BINARY,
        bank,
        ablate_arm_configs(base_arm),
        OUTPUT_DIR / f"{record}-configs",
        seeds,
        explore,
        compress,
        "s2b",
    )
    rows = run_jobs_by_seed(record, jobs, deadline=deadline, output_root=OUTPUT_DIR)
    return analyze_stage(
        record, rows, reads=reads, control="swap", decide=False, output_root=OUTPUT_DIR
    )


def run_overnight(trial: bool, budget_hours: float = 8.0) -> dict[str, Any]:
    """Full overnight orchestrator: Stage 0 -> Stage 1 -> Stage 2A or 2B."""
    deadline = None if trial else (time.monotonic() + budget_hours * 3600.0)
    gate_res = run_gate(trial)
    screen_res = run_screen(trial, deadline=deadline)
    decision = screen_res["decision"]
    if decision["branch"] == "confirm":
        stage2 = run_confirm(trial, winner=str(decision["winner"]), deadline=deadline)
    else:
        stage2 = run_ablate(trial, base_arm=str(decision["winner"]), deadline=deadline)
    return {"gate": gate_res, "screen": screen_res, "stage2": stage2}


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("gate", "screen", "confirm", "ablate", "overnight")
    )
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--winner", default=None, help="Override Stage 2A/2B base arm")
    parser.add_argument(
        "--budget-hours",
        type=float,
        default=8.0,
        help="Hard wall-clock budget in hours (stops cleanly between complete seeds)",
    )
    args = parser.parse_args(argv)
    if args.stage == "gate":
        run_gate(args.trial)
    elif args.stage == "screen":
        run_screen(args.trial)
    elif args.stage == "confirm":
        run_confirm(args.trial, winner=args.winner)
    elif args.stage == "ablate":
        run_ablate(args.trial, base_arm=args.winner)
    else:
        run_overnight(args.trial, budget_hours=args.budget_hours)


if __name__ == "__main__":
    main()
