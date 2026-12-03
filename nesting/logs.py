"""Parse Sparrow logs for perturbation events, density progress, and paired tests.

Reads elapsed ``[HH:MM:SS] <main>`` lines across exploration (``[EXPL]``, where
kicks fire when overlap repair stalls) and compression (``[CMPR]``). Densities in
logs are percentages in [0, 100].
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from .runner import OUTPUT

# Minimum density gain (percentage points) counted as a meaningful jump.
JUMP = 0.2

# Elapsed solver clock prefix in Sparrow stdout logs (not wall-clock time-of-day).
_CLOCK = r"\[(\d+):(\d+):(\d+)\] <main> "
_FOUND = re.compile(
    _CLOCK + r"\[EXPL\] feasible solution found! \(width: [\d.]+, dens: ([\d.]+)%\)"
)
# Match [\w.+-]+ for moved because the solver can log NaN when displacement fails.
_KICK = re.compile(
    _CLOCK + r"\[KICK\] kind: (\w+), repaired: (true|false), moved: ([\w.+-]+)"
)


def _seconds(hours: str, minutes: str, seconds: str) -> float:
    return 3600.0 * int(hours) + 60.0 * int(minutes) + int(seconds)


def log_text(record: str, key: str, *, output_root: Path | None = None) -> str:
    """Read ``<root>/<record>/<key>/stdout.log`` for one completed solver run."""
    root = OUTPUT if output_root is None else output_root
    return (root / record / key / "stdout.log").read_text(encoding="utf-8")


def kick_events(text: str) -> list[dict[str, Any]]:
    """Extract every logged kick event: elapsed seconds, kind, repaired flag, moved.

    A kick is a perturbation applied after overlap repair stalls; ``moved`` is the
    normalized piece displacement logged by the solver (may be ``NaN``).
    """
    return [
        {
            "seconds": _seconds(hours, minutes, seconds),
            "kind": kind,
            "repaired": repaired == "true",
            "moved": float(moved),
        }
        for hours, minutes, seconds, kind, repaired, moved in _KICK.findall(text)
    ]


def kick_split_summary(
    events: Iterable[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Summarize kicks per kind and split displacement by repaired vs failed."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        groups[str(ev["kind"])].append(ev)
    out: dict[str, dict[str, float]] = {}
    for kind, mine in sorted(groups.items()):
        repaired = [e for e in mine if e["repaired"]]
        failed = [e for e in mine if not e["repaired"]]
        # Keep NaN-moved events in kick counts, but exclude NaNs from mean displacement.
        rep_moved = [e["moved"] for e in repaired if not np.isnan(e["moved"])]
        fail_moved = [e["moved"] for e in failed if not np.isnan(e["moved"])]
        all_moved = [e["moved"] for e in mine if not np.isnan(e["moved"])]
        out[kind] = {
            "kicks": float(len(mine)),
            "repaired": float(len(repaired)),
            "repair_rate": float(len(repaired) / len(mine)),
            "mean_moved_repaired": (
                float(np.mean(rep_moved)) if rep_moved else float("nan")
            ),
            "mean_moved_failed": (
                float(np.mean(fail_moved)) if fail_moved else float("nan")
            ),
            "mean_moved_all": (
                float(np.mean(all_moved)) if all_moved else float("nan")
            ),
        }
    return out


def warm_kick_diagnostics(
    record: str,
    rows: Sequence[dict[str, Any]],
    *,
    output_root: Path | None = None,
    texts: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate kick stats by arm and ``instance | arm`` with run counts.

    Used by warm-start experiments whose reports group both pooled ``arm`` totals
    and per-problem ``instance | arm`` buckets as ``{"runs": n, "by_kind": ...}``.
    """
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        key = str(row["key"])
        txt = (
            texts[key]
            if texts is not None
            else log_text(record, key, output_root=output_root)
        )
        evs = kick_events(txt)
        for bucket in (str(row["arm"]), f"{row['instance']} | {row['arm']}"):
            buckets[bucket].extend(evs)
            counts[bucket] += 1
    return {
        bucket: {"runs": counts[bucket], "by_kind": kick_split_summary(ev)}
        for bucket, ev in sorted(buckets.items())
    }


def cold_kick_diagnostics(
    record: str,
    rows: Sequence[dict[str, Any]],
    *,
    output_root: Path | None = None,
    texts: Mapping[str, str] | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Aggregate kick stats per ``instance | arm`` as a flat kind-summary mapping.

    Used by cold-start benchmarks where callers read ``kicks["inst | arm"][kind]``
    directly without an extra ``runs``/``by_kind`` wrapper.
    """
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = str(row["key"])
        txt = (
            texts[key]
            if texts is not None
            else log_text(record, key, output_root=output_root)
        )
        buckets[f"{row['instance']} | {row['arm']}"].extend(kick_events(txt))
    return {k: kick_split_summary(ev) for k, ev in sorted(buckets.items())}


def explore_gain(text: str, start_density: float, seconds: float) -> float:
    """Return exploration density gain (percentage points) over ``start_density``.

    Reads ``[EXPL]`` feasible lines up to ``seconds`` and clamps negative gains to 0.
    """
    found = [
        float(density)
        for hours, minutes, second, density in _FOUND.findall(text)
        if _seconds(hours, minutes, second) <= seconds
    ]
    return max(0.0, max(found, default=start_density) - start_density)


def explore_density_at(text: str, seconds: float) -> float:
    """Return best feasible exploration density (%) up to ``seconds`` (0 if none)."""
    return explore_gain(text, 0.0, seconds)


def build_cold_trajectory_views(
    rows: Sequence[dict[str, Any]],
    texts: Mapping[str, str],
    reads: Sequence[int],
) -> dict[str, dict[str, float]]:
    """Build per-run density maps at ``reads`` times, ``explore_end``, and ``final``.

    Each row in ``rows`` must provide ``key``, ``explore_density`` (density after
    exploration), and ``density`` (density after final compression), with matching
    string keys present in ``texts``.
    """
    views: dict[str, dict[str, float]] = {
        f"explore {sec} s": {
            key: explore_density_at(txt, sec) for key, txt in texts.items()
        }
        for sec in reads
    }
    views["explore_end"] = {str(r["key"]): float(r["explore_density"]) for r in rows}
    views["final"] = {str(r["key"]): float(r["density"]) for r in rows}
    return views


def jump_rate(changes: Sequence[float], threshold: float = JUMP) -> float:
    """Return the fraction of density changes strictly greater than ``threshold``."""
    return float(np.mean(np.asarray(changes, dtype=float) > threshold))


def guarded_wilcoxon(diffs: Sequence[float]) -> float:
    """Return two-sided Wilcoxon signed-rank p-value, or 1.0 when all diffs are zero."""
    arr = np.asarray(diffs, dtype=float)
    # Drop floating-point noise below 1e-12 so zero_method="wilcox" does not rank ties.
    nonzero = arr[np.abs(arr) > 1e-12]
    if nonzero.size == 0:
        return 1.0
    # SciPy's type stubs do not expose .pvalue cleanly across versions.
    w_res: Any = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
    return float(w_res.pvalue)
