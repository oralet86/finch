"""Unit tests for cold-start (from-scratch) solver benchmark job balancing and stats."""

from __future__ import annotations

from pathlib import Path

import pytest

from nesting import cold_benchmark, runner


def test_cold_jobs_balance_all_four_slots_and_fit_40min(tmp_path: Path) -> None:
    cfg = tmp_path / "sobol_06.json"
    cfg.write_text("{}", encoding="utf-8")
    dcfg = tmp_path / "default.json"
    dcfg.write_text("{}", encoding="utf-8")
    # Pass the same binary path to both arms so control and method share identical I/O.
    jobs = cold_benchmark.cold_jobs(
        Path("vendor/sparrow-strategy"),
        Path("vendor/sparrow-strategy"),
        "sobol_06",
        cfg,
        ("gardeyn4",),
        cold_benchmark.SIGNAL_SEEDS,
        cold_benchmark.SIGNAL_EXPLORE,
        cold_benchmark.SIGNAL_COMPRESS,
        control_cfg_path=dcfg,
    )
    # 16 evaluation seeds x 2 arms (baseline "swap" and candidate "sobol_06") = 32 jobs.
    assert len(jobs) == 2 * len(cold_benchmark.SIGNAL_SEEDS)
    assert len({j.key for j in jobs}) == len(jobs)
    # Across 8 four-job parallel waves, each arm must run 4 times in each CPU slot.
    n_slots = len(runner.SHARED_PAIRS)
    slot_counts = {slot: {"swap": 0, "sobol_06": 0} for slot in range(n_slots)}
    for pos, job in enumerate(jobs):
        arm = str(dict(job.extra)["arm"])
        slot_counts[pos % n_slots][arm] += 1
    for slot in range(n_slots):
        assert slot_counts[slot]["swap"] == 4
        assert slot_counts[slot]["sobol_06"] == 4
    # Smoke-trial seeds must never overlap with evaluation seeds.
    assert set(cold_benchmark.TRIAL_SEEDS).isdisjoint(cold_benchmark.SIGNAL_SEEDS)
    # 32 jobs / 4 parallel CPU slots = 8 waves x (240 + 60 s) = 40.0 wall minutes.
    assert cold_benchmark.estimate_wall_minutes(jobs) == pytest.approx(40.0)


def test_paired_seed_summary_student_t_and_bootstrap_ci() -> None:
    # Inputs are 2D strip-packing utilization percentages in [0, 100].
    arm = [78.0, 78.2, 77.9, 78.4, 78.1, 78.3, 77.8, 78.5]
    ctrl = [77.4, 77.5, 77.5, 77.6, 77.4, 77.5, 77.4, 77.6]
    s = cold_benchmark.paired_seed_summary(arm, ctrl, draws=500, seed=0)
    assert s["pairs"] == 8.0
    assert s["mean_diff"] > 0.5
    # Student-t CI must be wider than percentile bootstrap at small n.
    assert (s["t_ci_high"] - s["t_ci_low"]) > (s["boot_ci_high"] - s["boot_ci_low"])
    assert s["t_ci_low"] > 0.4
    assert s["wins"] == 8.0
    assert s["losses"] == 0.0
    assert s["wilcoxon_p"] < 0.02
    assert s["strip_length_reduction_pct"] > 0.7
    assert s["waste_share_reduction_pct"] > 2.5
