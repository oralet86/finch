"""Compare a candidate Sparrow strategy against default swap from cold start.

Cold-start runs begin from scratch (t = 0) with an exploration phase followed by a
compression phase; both the candidate strategy and the baseline ``swap`` config run
on the same ``sparrow-strategy`` binary so binary I/O overhead stays identical.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from . import geometry, logs, runner, strategy_suite

logger = logging.getLogger(__name__)

PLAIN_BINARY = runner.PLAIN_BINARY
STRATEGY_BINARY = runner.STRATEGY_BINARY
OUTPUT_DIR = runner.REPOSITORY_ROOT / "runs" / "exp-cold1"
DEFAULT_METHOD_CONFIG = (
    runner.REPOSITORY_ROOT
    / "runs"
    / "exp-surface1"
    / "surface1-confirm-early-configs"
    / "observed_best.json"
)

SIGNAL_INSTANCE = "gardeyn4"
# 16 evaluation seeds x 2 arms x 5 min / 4 concurrent CPU slots = 40 wall minutes.
SIGNAL_SEEDS: tuple[int, ...] = tuple(range(401, 417))
# Disjoint seeds used only for short smoke trials.
TRIAL_SEEDS: tuple[int, ...] = (901, 902)
# Phase budgets in seconds (80% explore, 20% compress) and explore checkpoints.
SIGNAL_EXPLORE = 240
SIGNAL_COMPRESS = 60
SIGNAL_READS: tuple[int, ...] = (60, 120, 180, 240)


def _write_default_swap_config(path: Path) -> Path:
    return runner.write_json_config(path, strategy_suite.default_strategy_config())


def cold_jobs(
    control_binary: Path,
    strategy_binary: Path,
    method_name: str,
    method_cfg_path: Path,
    instances: Sequence[str],
    seeds: Sequence[int],
    explore: int,
    compress: int,
    *,
    control_cfg_path: Path | None = None,
    prefix: str = "cold",
) -> list[runner.Job]:
    """Build cold-start paired jobs balanced across the 4 parallel CPU-slot waves.

    For a single instance, flipping pair order across 2-seed waves gives
    ``[ctrl, method, method, ctrl]`` on even waves and ``[method, ctrl, ctrl, method]``
    on odd waves so both arms run equally often on each of the 4 concurrent CPU slots.
    """
    cfg_resolved = str(method_cfg_path.resolve())
    ctrl_flags: tuple[str, ...] = (
        ("--strategy-config", str(control_cfg_path.resolve()))
        if control_cfg_path is not None
        else ()
    )
    jobs: list[runner.Job] = []
    for idx, seed in enumerate(seeds):
        for name in instances:
            source = runner.instance_path(name)
            ctrl_job = runner.Job(
                key=f"{prefix}-{name}-s{seed}-swap",
                input_path=source,
                seed=seed,
                explore=explore,
                compress=compress,
                binary=control_binary,
                extra=(("instance", name), ("arm", "swap")),
                flags=ctrl_flags,
            )
            method_job = runner.Job(
                key=f"{prefix}-{name}-s{seed}-{method_name}",
                input_path=source,
                seed=seed,
                explore=explore,
                compress=compress,
                binary=strategy_binary,
                extra=(("instance", name), ("arm", method_name)),
                flags=("--strategy-config", cfg_resolved),
            )
            # Period-4 pattern (idx % 4 in {0, 3}) balances arms across 4 CPU slots.
            ctrl_first = (idx % 2 == 0) ^ ((idx // 2) % 2 == 1)
            pair = (ctrl_job, method_job) if ctrl_first else (method_job, ctrl_job)
            jobs.extend(pair)
    return jobs


def _explore_density_at(text: str, sec: int) -> float:
    """Return best feasible exploration density (%) logged up to ``sec`` seconds."""
    return logs.explore_density_at(text, sec)


def paired_seed_summary(
    arm_vals: Sequence[float],
    ctrl_vals: Sequence[float],
    *,
    draws: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired Student-t 95% CI, bootstrap CI, and Wilcoxon test on 0-100% densities."""
    a = np.asarray(arm_vals, dtype=float)
    c = np.asarray(ctrl_vals, dtype=float)
    if len(a) != len(c) or len(a) == 0:
        raise ValueError("arm_vals and ctrl_vals must have equal non-zero length")
    d = a - c
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t_lo = mean_d - t_crit * se_d
    t_hi = mean_d + t_crit * se_d

    rng = np.random.default_rng(seed)
    boot = np.empty(draws, dtype=float)
    for b in range(draws):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(np.mean(d[idx]))
    b_lo, b_hi = np.quantile(boot, [0.025, 0.975])

    p_val = logs.guarded_wilcoxon(d.tolist())
    # Strip length scales as 1/density and waste share is (100 - density).
    len_red = (1.0 - c / np.maximum(a, 1e-6)) * 100.0
    waste_share_red = (a - c) / np.maximum(100.0 - c, 1e-6) * 100.0
    return {
        "pairs": float(n),
        "arm_mean": float(np.mean(a)),
        "arm_median": float(np.median(a)),
        "arm_sd": float(np.std(a, ddof=1)) if n > 1 else 0.0,
        "ctrl_mean": float(np.mean(c)),
        "ctrl_median": float(np.median(c)),
        "ctrl_sd": float(np.std(c, ddof=1)) if n > 1 else 0.0,
        "mean_diff": mean_d,
        "median_diff": float(np.median(d)),
        "diff_sd": sd_d,
        "diff_se": se_d,
        "t_ci_low": float(t_lo),
        "t_ci_high": float(t_hi),
        "boot_ci_low": float(b_lo),
        "boot_ci_high": float(b_hi),
        "wins": float(np.sum(d > 1e-9)),
        "losses": float(np.sum(d < -1e-9)),
        "ties": float(np.sum(np.abs(d) <= 1e-9)),
        "wilcoxon_p": p_val,
        "strip_length_reduction_pct": float(np.mean(len_red)),
        "waste_share_reduction_pct": float(np.mean(waste_share_red)),
    }


def analyze_cold_runs(
    record: str,
    rows: Sequence[dict[str, Any]],
    method_name: str,
    reads: Sequence[int],
    expected_seeds: Sequence[int],
    *,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Verify cold-start validity, throughput parity, density checkpoints, and kicks.

    Kicks are perturbation moves triggered when overlap repair stalls; feasibility
    requires zero geometric overlap and log-vs-JSON density agreement.
    """
    meta = geometry.verify_solutions(
        rows, repo_root=runner.REPOSITORY_ROOT, cold_start=True, record=record
    )
    texts = {
        str(r["key"]): logs.log_text(record, str(r["key"]), output_root=OUTPUT_DIR)
        for r in rows
    }
    views = logs.build_cold_trajectory_views(rows, texts, reads)

    instances = sorted({str(r["instance"]) for r in rows})
    by_inst: dict[str, Any] = {}
    exp_set = list(expected_seeds)
    for inst in instances:
        mine = [r for r in rows if r["instance"] == inst]
        by_arm_seed: dict[tuple[str, int], dict[str, Any]] = {
            (str(r["arm"]), int(r["seed"])): r for r in mine
        }
        seeds = [
            s
            for s in exp_set
            if (method_name, s) in by_arm_seed and ("swap", s) in by_arm_seed
        ]
        missing = [s for s in exp_set if s not in seeds]
        if not seeds:
            raise RuntimeError(f"{record}/{inst}: zero complete paired seeds")

        inst_res: dict[str, Any] = {
            "expected_pairs": len(exp_set),
            "completed_pairs": len(seeds),
            "missing_seeds": missing,
            "truncated": bool(missing),
        }
        for view, vmap in views.items():
            arm_vals = [vmap[str(by_arm_seed[(method_name, s)]["key"])] for s in seeds]
            ctrl_vals = [vmap[str(by_arm_seed[("swap", s)]["key"])] for s in seeds]
            inst_res[view] = paired_seed_summary(arm_vals, ctrl_vals)

        # Check agreement between the last timed read and the exploration-end density.
        if reads:
            last_read = f"explore {max(reads)} s"
            max_parse_gap = max(
                abs(
                    views[last_read][str(r["key"])]
                    - views["explore_end"][str(r["key"])]
                )
                for r in mine
            )
            inst_res["max_explore_parse_gap"] = float(max_parse_gap)

        ctrl_eps = float(
            np.mean(
                [
                    float(by_arm_seed[("swap", s)]["evals_per_second"]) / 1e6
                    for s in seeds
                ]
            )
        )
        meth_eps = float(
            np.mean(
                [
                    float(by_arm_seed[(method_name, s)]["evals_per_second"]) / 1e6
                    for s in seeds
                ]
            )
        )
        inst_res["speed"] = {
            "swap_evals_m": ctrl_eps,
            "method_evals_m": meth_eps,
            "relative_delta": (meth_eps - ctrl_eps) / max(ctrl_eps, 1e-9),
        }
        inst_res["per_seed_final"] = [
            {
                "seed": s,
                "swap_explore": float(by_arm_seed[("swap", s)]["explore_density"]),
                "swap_final": float(by_arm_seed[("swap", s)]["density"]),
                "method_explore": float(
                    by_arm_seed[(method_name, s)]["explore_density"]
                ),
                "method_final": float(by_arm_seed[(method_name, s)]["density"]),
                "diff": float(by_arm_seed[(method_name, s)]["density"])
                - float(by_arm_seed[("swap", s)]["density"]),
            }
            for s in seeds
        ]
        by_inst[inst] = inst_res

    kicks = logs.cold_kick_diagnostics(
        record, rows, output_root=OUTPUT_DIR, texts=texts
    )

    result = {
        "record": record,
        "method_name": method_name,
        "meta": meta,
        "instances": by_inst,
        "kicks": kicks,
    }
    out_path = OUTPUT_DIR / f"{record}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing {out_path}")
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


estimate_wall_minutes = runner.estimate_wave_minutes


def run_cold_signal(
    *,
    trial: bool,
    instance: str = SIGNAL_INSTANCE,
    method_name: str = "sobol_06",
    method_cfg_path: Path = DEFAULT_METHOD_CONFIG,
    deadline_minutes: float | None = 46.0,
) -> dict[str, Any]:
    """Run a paired cold-start comparison of ``method_name`` vs baseline ``swap``."""
    record = "cold1-signal-trial" if trial else "cold1-signal"
    default_cfg = _write_default_swap_config(
        OUTPUT_DIR / f"{record}-configs" / "default_swap.json"
    )
    if trial:
        seeds: Sequence[int] = TRIAL_SEEDS
        explore, compress = 25, 5
        reads: Sequence[int] = (10, 25)
        deadline = None
    else:
        seeds = SIGNAL_SEEDS
        explore, compress = SIGNAL_EXPLORE, SIGNAL_COMPRESS
        reads = SIGNAL_READS
        deadline = (
            None
            if deadline_minutes is None
            else time.monotonic() + deadline_minutes * 60.0
        )

    # Pass STRATEGY_BINARY to both arms so both share identical binary I/O overhead.
    jobs = cold_jobs(
        STRATEGY_BINARY,
        STRATEGY_BINARY,
        method_name,
        method_cfg_path,
        (instance,),
        seeds,
        explore,
        compress,
        control_cfg_path=default_cfg,
        prefix="cold1",
    )
    collected = runner.run_batched(
        record, jobs, output_root=OUTPUT_DIR, deadline=deadline
    )

    res = analyze_cold_runs(
        record, collected, method_name, reads, expected_seeds=seeds, overwrite=trial
    )
    if trial:
        # Verify the smoke trial produced valid cold runs and parsed kicks on both arms.
        assert res["meta"]["valid_share"] == 1.0
        assert res["meta"]["warm_runs"] == 0.0
        assert res["meta"]["max_overlap_share"] <= geometry.MAX_OVERLAP_TOL
        assert res["meta"]["max_density_error"] <= geometry.DENSITY_PARITY_TOL
        sw_kicks = res["kicks"].get(f"{instance} | swap", {}).get("swap", {})
        me_kicks = (
            res["kicks"]
            .get(f"{instance} | {method_name}", {})
            .get("continuous_soft", {})
        )
        assert sw_kicks.get("kicks", 0.0) > 0.0, "trial saw no swap kicks"
        assert me_kicks.get("kicks", 0.0) > 0.0, "trial saw no continuous_soft kicks"
    return res


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description="Run cold-start signal benchmark.")
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--instance", default=SIGNAL_INSTANCE)
    parser.add_argument("--method-name", default="sobol_06")
    parser.add_argument("--method-config", type=Path, default=DEFAULT_METHOD_CONFIG)
    parser.add_argument("--deadline-minutes", type=float, default=46.0)
    args = parser.parse_args(argv)

    res = run_cold_signal(
        trial=args.trial,
        instance=args.instance,
        method_name=args.method_name,
        method_cfg_path=args.method_config,
        deadline_minutes=args.deadline_minutes,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
