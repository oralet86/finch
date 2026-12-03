"""Unit tests for core 2D strip-packing geometry, log parsing, and job runner."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from nesting import geometry, logs, runner

BIG = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]
SMALL = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]
BINARY = Path("sparrow-strategy")


def _item(kind: int, demand: int, points: list[list[float]]) -> dict[str, Any]:
    turns = {"rotation": {"mode": "discrete", "angles": [0, 180]}}
    shape = {"type": "simple_polygon", "data": points}
    return {"id": kind, "demand": demand, "orientation": turns, "shape": shape}


def _placed(kind: int, turn: float, x: float, y: float) -> dict[str, Any]:
    return {
        "item_id": kind,
        "transformation": {"rotation": turn, "translation": [x, y]},
    }


def _solution(placed: list[dict[str, Any]], length: float = 20.0) -> dict[str, Any]:
    return {
        "name": "toy",
        "strip_height": 10.0,
        "items": [_item(0, 2, BIG), _item(1, 1, SMALL)],
        "solution": {
            "strip_width": length,
            "layout": {"container_id": 0, "placed_items": placed},
        },
    }


def test_overlap_share_counts_pair_overlap_and_area_outside(tmp_path: Path) -> None:
    crossing = tmp_path / "crossing.json"
    placed = [
        _placed(0, 0.0, 0.0, 0.0),
        _placed(0, 0.0, 2.0, 0.0),
        _placed(1, 0.0, 10.0, 0.0),
    ]
    # Total area is 2*16 + 4 = 36; two 4x4 squares overlap on [2,4]x[0,4] (area 8).
    crossing.write_text(json.dumps(_solution(placed)), encoding="utf-8")
    assert geometry.overlap_share(crossing) == pytest.approx(8.0 / 36.0)

    outside = tmp_path / "outside.json"
    placed = [
        _placed(0, 0.0, 0.0, 0.0),
        _placed(0, 0.0, 17.0, 0.0),
        _placed(1, 0.0, 10.0, 0.0),
    ]
    # Placing a 4x4 square at x=17 overflows strip_width=20 by 1*4 = 4 area units.
    outside.write_text(json.dumps(_solution(placed)), encoding="utf-8")
    assert geometry.overlap_share(outside) == pytest.approx(4.0 / 36.0)


def test_jump_rate_uses_the_floored_gain() -> None:
    # Default jump threshold is > 0.2 density points, so 2 of 5 entries count (0.4).
    assert logs.jump_rate([-1.0, 0.0, 0.2, 0.21, 0.9]) == pytest.approx(0.4)


def test_bank_layouts_filters_extra_instances_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    rows = [
        {
            "instance": name,
            "layout_seed": seed,
            "stage": 120,
            "solution": f"{name}-{seed}.json",
        }
        for name in (*runner.INSTANCES, "gardeyn5")
        for seed in runner.BANK_SEEDS
    ]
    (tmp_path / f"{runner.BANK}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    # Default names filter out extra instances like gardeyn5; keep 3 layouts per name.
    default_layouts = runner.bank_layouts(120, 3)
    assert len(default_layouts) == len(runner.INSTANCES) * 3
    assert {name for name, _ in default_layouts} == set(runner.INSTANCES)

    extra_layouts = runner.bank_layouts(120, 5, names=("gardeyn4", "gardeyn5"))
    assert len(extra_layouts) == 2 * 5
    assert {name for name, _ in extra_layouts} == {"gardeyn4", "gardeyn5"}


def test_command_passes_extra_flags_after_the_usual_ones(tmp_path: Path) -> None:
    # Positional args: key, input_path, seed, explore_s, compress_s, binary.
    job = runner.Job(
        "k", tmp_path / "in.json", 3, 60, 5, BINARY, flags=("--soft-mode", "kick")
    )
    command = runner.sparrow_command(job, (0, 8))
    assert command[-2:] == ["--soft-mode", "kick"]
    assert command[command.index("-s") + 1] == "3"
    plain = runner.sparrow_command(
        runner.Job("k", tmp_path / "in.json", 3, 60, 5, BINARY), (0, 8)
    )
    assert plain == command[:-2]


SAMPLE_LOG = """\
[INFO] [00:00:00] <main> [EXPL] starting optimization with initial width: 99.9 (80.000%)
[INFO] [00:00:03] <main> [EXPL] feasible solution found! (width: 99.000, dens: 80.808%)
[INFO] [00:00:04] <main> [KICK] kind: soft, repaired: true, moved: 0.0310
[INFO] [00:00:09] <main> [KICK] kind: swap, repaired: false, moved: 0.0050
[INFO] [00:00:10] <main> [EXPL] feasible solution found! (width: 98.000, dens: 81.633%)
[INFO] [00:00:12] <main> [KICK] kind: soft, repaired: false, moved: NaN
"""


def test_kick_events_read_kind_outcome_and_distance() -> None:
    events = logs.kick_events(SAMPLE_LOG)
    assert [e["kind"] for e in events] == ["soft", "swap", "soft"]
    assert [e["repaired"] for e in events] == [True, False, False]
    assert events[0]["moved"] == pytest.approx(0.031)
    assert events[1]["seconds"] == 9.0
    assert math.isnan(events[2]["moved"])


def test_run_jobs_returns_only_the_jobs_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    # Pre-seeding status=ok causes run_jobs to skip subprocess execution and resume.
    lines = [{"key": k, "status": "ok", "arm": k} for k in ("stage1", "stage2")]
    (tmp_path / "shared.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8"
    )
    job = runner.Job("stage2", tmp_path / "in.json", 1, 1, 1, BINARY)
    rows = runner.run_jobs("shared", [job], [(0, 1)])
    assert [r["key"] for r in rows] == ["stage2"]


def test_a_soft_start_that_finds_nothing_keeps_its_valid_start() -> None:
    squeeze = (
        "[INFO] [00:00:00] <main> [EXPL] starting optimization with "
        "initial width: 99.9 (80.000%)\n"
        "[INFO] [00:00:00] <main> [SOFT] start loss: {loss}\n"
        "[INFO] [00:00:00] <main> [SEP] separating at width: 99.800 and loss: 160 K \n"
        "[INFO] [00:00:00] <main> [SOFT] squeeze: 1 items at softness 0.01, "
        "1 shrinks to width 99.800\n"
    )
    assert runner.reached_valid_layout(squeeze.format(loss="0"))
    assert not runner.reached_valid_layout(squeeze.format(loss="12.5"))


def test_explore_gain_reads_only_exploration_up_to_the_moment() -> None:
    found = "<main> [EXPL] feasible solution found! (width: 9.0, dens: "
    text = (
        f"[INFO] [00:00:10] {found}80.500%)\n"
        f"[INFO] [00:02:10] {found}81.000%)\n"
        "[INFO] [00:05:05] <main> [CMPR] finished, compressed from 81.0% to 81.4%\n"
    )
    # Arguments are (log_text, start_density_pct, cutoff_seconds).
    assert logs.explore_gain(text, 80.0, 120) == pytest.approx(0.5)
    assert logs.explore_gain(text, 80.0, 300) == pytest.approx(1.0)
    assert logs.explore_gain(text, 80.0, 5) == 0.0
    assert logs.explore_density_at(text, 120) == pytest.approx(80.5)


def test_guarded_wilcoxon_handles_all_zeros_and_signal() -> None:
    assert logs.guarded_wilcoxon([0.0, 0.0, 0.0]) == 1.0
    # 8 strictly positive diffs give exact two-sided Wilcoxon p = 2 / 2^8 = 0.0078.
    assert logs.guarded_wilcoxon([1.0, 1.2, 0.9, 1.1, 0.8, 1.3, 1.0, 0.95]) < 0.02
