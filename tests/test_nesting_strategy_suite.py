"""Unit tests for discrete soft-perturbation strategy configs, jobs, and routing."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from nesting import strategy_suite


def test_screen_arms_share_pool_and_budget_to_avoid_confounds() -> None:
    arms = strategy_suite.screen_arm_configs()
    assert set(arms) == {
        "swap",
        "squeeze",
        "soft_swap",
        "soft_relocate",
        "cluster",
        "mix_escalate",
    }
    for name, cfg in arms.items():
        assert cfg["pool_policy"] == {"type": "normal_best", "stddev": 0.25}, name
        assert cfg["sample_budget"] == {"type": "fixed", "scale": 1.0}, name
    # soft_swap targets 1 chronic blocker; cluster moves only colliding unfrozen pieces.
    assert arms["soft_swap"]["target_selector"] == {
        "type": "chronic_blocker",
        "pieces": 1,
    }
    assert arms["cluster"]["candidate_policy"] == {"type": "colliding_unfrozen"}
    assert arms["mix_escalate"]["kick_operator"]["local_candidates"] == {
        "type": "colliding_unfrozen"
    }


def test_screen_job_count_pairing_and_seed_ordering(
    bank: dict[tuple[str, int], Path], tmp_path: Path
) -> None:
    jobs = strategy_suite.arm_jobs_from_bank(
        Path("sparrow-strategy"),
        bank,
        strategy_suite.screen_arm_configs(),
        tmp_path / "cfgs",
        strategy_suite.SCREEN_SEEDS,
        strategy_suite.SCREEN_EXPLORE,
        strategy_suite.COMPRESS,
        "s1",
    )
    # 6 arms x 3 instances x 5 saved layouts (from bank fixture) x 3 seeds = 270 jobs.
    assert len(jobs) == 6 * 3 * 5 * 3
    assert len({j.key for j in jobs}) == len(jobs)
    assert [j.seed for j in jobs] == sorted(j.seed for j in jobs)
    for job in jobs:
        assert job.flags[0] == "--strategy-config"
        assert Path(job.flags[1]).is_file()


def test_kick_split_summary_separates_repaired_and_failed_displacement() -> None:
    events = [
        {"kind": "soft_squeeze", "repaired": True, "moved": 0.08},
        {"kind": "soft_squeeze", "repaired": False, "moved": 0.20},
        {"kind": "soft_squeeze", "repaired": False, "moved": 0.30},
        {"kind": "cluster_soft", "repaired": True, "moved": 0.02},
    ]
    out = strategy_suite.kick_split_summary(events)
    assert out["soft_squeeze"]["kicks"] == 3.0
    assert out["soft_squeeze"]["repair_rate"] == pytest.approx(1.0 / 3.0)
    assert out["soft_squeeze"]["mean_moved_repaired"] == pytest.approx(0.08)
    assert out["soft_squeeze"]["mean_moved_failed"] == pytest.approx(0.25)
    assert out["cluster_soft"]["repair_rate"] == pytest.approx(1.0)


def test_stage2_decision_rule_handles_sorting_outliers_and_nulls() -> None:
    # Arm b qualifies via single-instance gain >= 0.25 (pooled >= 0.02); arm a misses.
    mixed = {
        "gardeyn4": {
            "final": {
                "a - swap": {"mean_difference": 0.09},
                "b - swap": {"mean_difference": 0.30},
            }
        },
        "shirts": {
            "final": {
                "a - swap": {"mean_difference": 0.04},
                "b - swap": {"mean_difference": -0.05},
            }
        },
        "swim": {
            "final": {
                "a - swap": {"mean_difference": 0.05},
                "b - swap": {"mean_difference": -0.05},
            }
        },
        "pooled": {
            "final": {
                "a - swap": {"mean_difference": 0.06, "wins": 25, "losses": 15},
                "b - swap": {"mean_difference": 0.05, "wins": 24, "losses": 16},
            }
        },
    }
    res = strategy_suite.select_stage2_branch(mixed)
    assert res["branch"] == "confirm" and res["winner"] == "b"

    # Arm with wins <= losses fails the outlier guard and routes to ablation.
    outlier = {
        "gardeyn4": {"final": {"squeeze - swap": {"mean_difference": 0.40}}},
        "shirts": {"final": {"squeeze - swap": {"mean_difference": -0.02}}},
        "swim": {"final": {"squeeze - swap": {"mean_difference": -0.02}}},
        "pooled": {
            "final": {
                "squeeze - swap": {"mean_difference": 0.12, "wins": 10, "losses": 30}
            }
        },
    }
    assert strategy_suite.select_stage2_branch(outlier)["branch"] == "ablate"

    # When no arm meets promotion thresholds, Stage 2 routes to ablation.
    null = {
        "gardeyn4": {"final": {"squeeze - swap": {"mean_difference": 0.02}}},
        "shirts": {"final": {"squeeze - swap": {"mean_difference": -0.01}}},
        "swim": {"final": {"squeeze - swap": {"mean_difference": 0.01}}},
        "pooled": {
            "final": {
                "squeeze - swap": {"mean_difference": 0.007, "wins": 23, "losses": 22}
            }
        },
    }
    assert strategy_suite.select_stage2_branch(null)["branch"] == "ablate"


def test_stratified_paired_summary_works_for_single_layout_and_multi_instance() -> None:
    # Bootstrap needs >= 2 layouts per stratum, so a 1-layout input yields NaN CIs.
    one_arm = [{"instance": "a", "layout": "a-1", "seed": 1, "change": 0.3}]
    one_ctrl = [{"instance": "a", "layout": "a-1", "seed": 1, "change": 0.1}]
    single = strategy_suite.stratified_paired_summary(
        one_arm, one_ctrl, np.random.default_rng(0)
    )
    assert single["mean_difference"] == pytest.approx(0.2)
    assert math.isnan(single["low"])

    # 2 instances x 2 layouts x 2 seeds: all arm changes (0.4) beat the 0.2 jump bar.
    arm, ctrl = [], []
    for inst in ("a", "b"):
        for ls in (1, 2):
            for s in (1, 2):
                arm.append(
                    {
                        "instance": inst,
                        "layout": f"{inst}-{ls}",
                        "seed": s,
                        "change": 0.4,
                    }
                )
                ctrl.append(
                    {
                        "instance": inst,
                        "layout": f"{inst}-{ls}",
                        "seed": s,
                        "change": 0.1,
                    }
                )
    pooled = strategy_suite.stratified_paired_summary(
        arm, ctrl, np.random.default_rng(0), stratify_by_instance=True
    )
    assert pooled["mean_difference"] == pytest.approx(0.3)
    assert pooled["low"] == pytest.approx(0.3) and pooled["high"] == pytest.approx(0.3)
    assert pooled["jump_rate_diff"] == pytest.approx(1.0)


def test_gate_jobs_alternate_order_across_seeds(tmp_path: Path) -> None:
    jobs = strategy_suite.gate_jobs(
        Path("sparrow-simd"), Path("sparrow-strategy"), tmp_path / "gate-cfgs"
    )
    # 2 benchmark instances x 2 binaries (plain, strategy_default) x 4 seeds = 16 jobs.
    assert len(jobs) == 2 * 2 * 4
    # Seed 1 (indices 0..3) queues plain first; seed 2 (indices 4..7) flips order.
    assert dict(jobs[0].extra)["arm"] == "plain"
    assert dict(jobs[1].extra)["arm"] == "strategy_default"
    assert dict(jobs[4].extra)["arm"] == "strategy_default"
    assert dict(jobs[5].extra)["arm"] == "plain"
