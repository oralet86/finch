"""Run pinned parallel Sparrow jobs with JSONL resume and config helpers.

``PLAIN_BINARY`` is the unmodified build (``sparrow-simd``) and
``STRATEGY_BINARY`` is the configurable build (``sparrow-strategy``) that accepts
a ``--strategy-config`` JSON file overriding its perturbation and search rules.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import re
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import verify_solutions

logger = logging.getLogger(__name__)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
INSTANCE_DIRECTORY = REPOSITORY_ROOT / "data" / "sparrow" / "input"
OUTPUT = REPOSITORY_ROOT / "runs" / "nesting-gap"
PLAIN_BINARY = REPOSITORY_ROOT / "vendor" / "sparrow-simd"
STRATEGY_BINARY = REPOSITORY_ROOT / "vendor" / "sparrow-strategy"

# Virtual address space limit (6 GB) and internal solver threads per concurrent job.
MEMORY_BYTES = 6_000_000_000
WORKERS = 3
# 8-core/16-thread host pairs (i, i+8): 4 concurrent jobs, each on 2 physical cores.
SHARED_PAIRS = ((0, 8, 1, 9), (2, 10, 3, 11), (4, 12, 5, 13), (6, 14, 7, 15))
_SCALE = {"": 1.0, "K": 1e3, "M": 1e6}

# Standard benchmark problem names stored under INSTANCE_DIRECTORY.
INSTANCES = ("swim", "shirts", "mao", "trousers", "jakobs2", "gardeyn4")
# Shared bank of saved warm-start solution JSONs indexed by (instance, layout_seed).
BANK = "layout-bank"
BANK_SEEDS = (1, 2, 3, 4, 5)
Layouts = dict[tuple[str, int], Path]
Bank = Layouts


def _json_default(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialise {type(value).__name__}")


class Recorder:
    """Append-only JSONL record store with thread-safe writes and resume by key."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def done(self) -> dict[str, dict[str, Any]]:
        """Return completed records (``status == 'ok'``) keyed by ``key``."""
        if not self.path.is_file():
            return {}
        records = [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return {r["key"]: r for r in records if r.get("status") == "ok"}

    def write(self, record: dict[str, Any]) -> None:
        """Append one record as a JSON line."""
        line = json.dumps(record, default=_json_default)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


@dataclass(frozen=True)
class Job:
    """Specification for one Sparrow solver invocation.

    ``explore`` and ``compress`` are wall-clock time budgets in seconds for the two
    solver phases; ``extra`` holds immutable metadata pairs copied into the output
    record; ``flags`` are extra CLI flags appended at the end of the command.
    """

    key: str
    input_path: Path
    seed: int
    explore: int
    compress: int
    binary: Path
    extra: tuple[tuple[str, object], ...] = ()
    flags: tuple[str, ...] = ()


def _evals(text: str) -> float:
    match = re.search(r"\[EXPL\] finished.*evals/s: ([\d.]+) ?([KM]?)", text)
    if match is None:
        raise RuntimeError("no exploration summary in the sparrow log")
    return float(match.group(1)) * _SCALE[match.group(2)]


def reached_valid_layout(text: str) -> bool:
    """Return True if the solver log records an overlap-free final layout.

    Sparrow accepts an input layout unchecked, so the final output is overlap-free
    only if initial separation loss was 0 or exploration/compression found a valid
    layout.
    """
    # Trailing space after "loss: 0 " prevents matching fractional values like 0.12.
    start_valid = re.search(r"\[SEP\] separating at width: [\d.]+ and loss: 0 ", text)
    soft_start_valid = re.search(r"\[SOFT\] start loss: 0$", text, re.MULTILINE)
    return (
        start_valid is not None
        or soft_start_valid is not None
        or "[EXPL] feasible solution found" in text
        or "[CMPR] success" in text
    )


def sparrow_command(job: Job, cpus: Sequence[int]) -> list[str]:
    """Build the Linux ``prlimit`` + ``taskset`` command for ``job``.

    Extra ``job.flags`` are placed last so callers can append optional switches
    after the required solver arguments.
    """
    return [
        "prlimit",
        f"--as={MEMORY_BYTES}",
        "--",
        "taskset",
        "-c",
        ",".join(str(c) for c in cpus),
        str(job.binary.resolve()),
        "-i",
        str(job.input_path.resolve()),
        "-e",
        str(job.explore),
        "-c",
        str(job.compress),
        "-s",
        str(job.seed),
        "--workers",
        str(WORKERS),
        *job.flags,
    ]


def run_job(job: Job, directory: Path, cpus: Sequence[int]) -> dict[str, object]:
    """Execute one pinned solver run and return densities (%) and evals/second."""
    directory.mkdir(parents=True, exist_ok=True)
    command = sparrow_command(job, cpus)
    with (
        (directory / "stdout.log").open("w") as out,
        (directory / "stderr.log").open("w") as err,
    ):
        # Run inside directory so Sparrow writes its relative output/ files there.
        completed = subprocess.run(command, cwd=directory, stdout=out, stderr=err)
    if completed.returncode != 0:
        raise RuntimeError(f"sparrow exited {completed.returncode} in {directory}")
    text = (directory / "stdout.log").read_text(encoding="utf-8")
    # Sparrow names final_<stem>.json from the JSON's "name" field rather than filename.
    stem = json.loads(job.input_path.read_text(encoding="utf-8"))["name"]
    solution = directory / "output" / f"final_{stem}.json"
    final = re.search(
        r"\[CMPR\] finished, compressed from ([\d.]+)% to ([\d.]+)%", text
    )
    if not solution.is_file() or final is None:
        raise RuntimeError(f"sparrow left no result in {directory}")
    # Drop unused SVG drawings and output/log.txt (exact duplicate of stdout.log).
    out_dir = directory / "output"
    (out_dir / "log.txt").unlink(missing_ok=True)
    for svg in out_dir.glob("*.svg"):
        svg.unlink(missing_ok=True)
    return {
        "key": job.key,
        "status": "ok",
        "seed": job.seed,
        "explore": job.explore,
        "compress": job.compress,
        "binary": job.binary.name,
        "flags": list(job.flags),
        "cpus": list(cpus),
        "explore_density": float(final.group(1)),
        "density": float(final.group(2)),
        "evals_per_second": _evals(text),
        "warm": "[OPT] warm starting" in text,
        "feasible": reached_valid_layout(text),
        "solution": str(solution.relative_to(REPOSITORY_ROOT)),
        **dict(job.extra),
    }


def run_jobs(
    name: str,
    jobs: Sequence[Job],
    cpu_sets: Sequence[Sequence[int]],
    *,
    output_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Run ``jobs`` across ``cpu_sets`` with JSONL resume; return matching records."""
    root = OUTPUT if output_root is None else output_root
    root.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(root / f"{name}.jsonl")
    done = recorder.done()
    # Lease one CPU core-pair set per active worker thread.
    free: queue.Queue[Sequence[int]] = queue.Queue()
    for cpus in cpu_sets:
        free.put(cpus)

    def work(job: Job) -> None:
        cpus = free.get()
        try:
            recorder.write(run_job(job, root / name / job.key, cpus))
        finally:
            free.put(cpus)
        logger.info("%s %s done", name, job.key)

    todo = [job for job in jobs if job.key not in done]
    with ThreadPoolExecutor(len(cpu_sets)) as executor:
        for future in [executor.submit(work, job) for job in todo]:
            future.result()
    finished = recorder.done()
    return [finished[job.key] for job in jobs]


def run_batched(
    record: str,
    jobs: Sequence[Job],
    *,
    output_root: Path | None = None,
    deadline: float | None = None,
    margin_seconds: float = 30.0,
) -> list[dict[str, Any]]:
    """Run ``jobs`` in wave-sized batches and stop before ``deadline``.

    ``deadline`` must be a ``time.monotonic()`` timestamp. Running one wave of
    ``len(SHARED_PAIRS)`` jobs at a time ensures early stopping keeps complete
    balanced waves.
    """
    collected: list[dict[str, Any]] = []
    batch_size = len(SHARED_PAIRS)
    for start_idx in range(0, len(jobs), batch_size):
        batch = jobs[start_idx : start_idx + batch_size]
        if deadline is not None:
            est_sec = max(j.explore + j.compress for j in batch)
            if deadline - time.monotonic() < est_sec + margin_seconds:
                logger.warning(
                    "%s: stopping before wave %d (%.0f s left < %d + %.0f s)",
                    record,
                    start_idx // batch_size,
                    deadline - time.monotonic(),
                    est_sec,
                    margin_seconds,
                )
                break
        collected.extend(run_jobs(record, batch, SHARED_PAIRS, output_root=output_root))
    return collected


def estimate_wave_minutes(
    jobs: Sequence[Job], n_workers: int = len(SHARED_PAIRS)
) -> float:
    """Estimate wall-clock minutes for ``jobs`` assuming uniform wave duration."""
    if not jobs:
        return 0.0
    waves = math.ceil(len(jobs) / n_workers)
    dur = max(j.explore + j.compress for j in jobs)
    return waves * dur / 60.0


def instance_path(name: str) -> Path:
    """Return the path to problem JSON ``<INSTANCE_DIRECTORY>/<name>.json``."""
    return INSTANCE_DIRECTORY / f"{name}.json"


def bank_layouts(
    stage: int,
    count: int,
    record: str = BANK,
    names: Sequence[str] = INSTANCES,
) -> Layouts:
    """Load saved warm-start solution paths for ``stage`` seconds per instance.

    Reads ``<OUTPUT>/<record>.jsonl`` (rows with ``instance``, ``layout_seed``,
    ``stage``, and ``solution``) and returns the first ``count`` layouts per
    requested instance in ``names``.
    """
    path = OUTPUT / f"{record}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run the layout bank first")
    wanted = set(names)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    found: Layouts = {}
    for row in sorted(rows, key=lambda r: (r["instance"], r["layout_seed"])):
        if (
            row["instance"] in wanted
            and row["stage"] == stage
            and row["layout_seed"] in BANK_SEEDS[:count]
        ):
            found[(row["instance"], row["layout_seed"])] = (
                REPOSITORY_ROOT / row["solution"]
            )
    for name in {instance for instance, _ in found}:
        if sum(instance == name for instance, _ in found) < count:
            raise ValueError(f"{name}: fewer than {count} layouts of {stage} s")
    if not found:
        raise ValueError(f"no banked layouts of {stage} s")
    return found


def write_json_config(path: Path, config: Mapping[str, Any]) -> Path:
    """Write one solver strategy JSON file and create parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def write_configs(
    directory: Path, configs: Mapping[str, Mapping[str, Any]]
) -> dict[str, Path]:
    """Write each named solver strategy dict to ``<directory>/<name>.json``."""
    directory.mkdir(parents=True, exist_ok=True)
    return {
        name: write_json_config(directory / f"{name}.json", cfg)
        for name, cfg in configs.items()
    }


def gate_jobs(
    plain_binary: Path,
    strategy_binary: Path,
    cfg_dir: Path,
    default_config: Mapping[str, Any],
    instances: Sequence[str],
    seeds: Sequence[int],
    explore: int,
    compress: int,
) -> list[Job]:
    """Build paired throughput-check jobs comparing plain vs default strategy binary."""
    cfg_path = write_json_config(cfg_dir / "default.json", default_config)
    jobs: list[Job] = []
    for i, seed in enumerate(seeds):
        for name in instances:
            source = instance_path(name)
            plain_job = Job(
                key=f"gate-plain-{name}-s{seed}",
                input_path=source,
                seed=seed,
                explore=explore,
                compress=compress,
                binary=plain_binary,
                extra=(("instance", name), ("arm", "plain")),
            )
            strat_job = Job(
                key=f"gate-strategy-{name}-s{seed}",
                input_path=source,
                seed=seed,
                explore=explore,
                compress=compress,
                binary=strategy_binary,
                extra=(("instance", name), ("arm", "strategy_default")),
                flags=("--strategy-config", str(cfg_path.resolve())),
            )
            # Alternate pair order across seeds so CPU-slot boost differences cancel.
            jobs.extend(
                (plain_job, strat_job) if i % 2 == 0 else (strat_job, plain_job)
            )
    return jobs


def run_speed_gate(
    *,
    record: str,
    default_config: Mapping[str, Any],
    instances: Sequence[str],
    seeds: Sequence[int],
    explore: int,
    compress: int,
    speed_parity_limit: float = 0.02,
    trial: bool = False,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Verify ``STRATEGY_BINARY`` matches ``PLAIN_BINARY`` evals/s within tolerance.

    When ``trial=True``, records ``passed_speed_gate`` without raising on a speed
    mismatch so short smoke tests can inspect the report.
    """
    root = OUTPUT if output_root is None else output_root
    jobs = gate_jobs(
        PLAIN_BINARY,
        STRATEGY_BINARY,
        root / f"{record}-configs",
        default_config,
        instances,
        seeds,
        explore,
        compress,
    )
    rows = run_jobs(record, jobs, SHARED_PAIRS, output_root=root)
    meta = verify_solutions(rows, repo_root=REPOSITORY_ROOT, record=record)
    report: dict[str, Any] = {"record": record, "meta": meta, "instances": {}}
    max_abs_delta = 0.0
    for name in instances:
        plain = [r for r in rows if r["instance"] == name and r["arm"] == "plain"]
        strat = [
            r for r in rows if r["instance"] == name and r["arm"] == "strategy_default"
        ]
        plain_eps = float(np.mean([float(r["evals_per_second"]) for r in plain]))
        strat_eps = float(np.mean([float(r["evals_per_second"]) for r in strat]))
        rel = (strat_eps - plain_eps) / plain_eps
        # Two-sided check catches unexpected slowdowns and accidental build mismatches.
        max_abs_delta = max(max_abs_delta, abs(rel))
        report["instances"][name] = {
            "plain_evals_m": plain_eps / 1e6,
            "strategy_evals_m": strat_eps / 1e6,
            "relative_speed_delta": rel,
            "plain_mean_density": float(np.mean([float(r["density"]) for r in plain])),
            "strategy_mean_density": float(
                np.mean([float(r["density"]) for r in strat])
            ),
        }
    report["passed_speed_gate"] = max_abs_delta <= speed_parity_limit
    (root / f"{record}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Speed gate (%s): %s", record, json.dumps(report))
    if not trial and not report["passed_speed_gate"]:
        raise RuntimeError(
            f"Speed parity gate failed: max |delta| = {max_abs_delta:.3%} "
            f"> {speed_parity_limit:.1%}"
        )
    return report
