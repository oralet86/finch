<p align="center">
  <img src="assets/finch-banner.svg" alt="finch logo" width="800" />
</p>

# finch

Adaptive control of perturbation moves in 2D irregular strip packing (nesting), built on top of [Sparrow](https://github.com/JeroenGar/sparrow) and `jagua-rs`.

## Goal

Sparrow packs irregular polygons into a fixed-height strip by repeatedly shrinking the strip by 0.1% and repairing overlaps with fast single-piece moves (~2–4M evaluations/s on CPU). When overlap repair stalls, Sparrow pulls a layout from its search pool, applies a perturbation ("kick", by default swapping two large pieces), and tries to repair again. After exploration ends, Sparrow runs a final compression phase.

This project keeps Sparrow's CPU local search intact and exposes the kick step via a modified Sparrow binary (`vendor/sparrow-strategy --strategy-config <json>`). Instead of only swapping two pieces, kicks are parameterized in a continuous 6D soft-perturbation space:

- `softness`: temporary overlap-penalty reduction on targeted pieces (which ramp back to solid during repair).
- `squeeze_scale`: strip compression during the kick, scaled by remaining headroom (`1 - density`).
- `leak`: softness spill from targeted pieces to non-target pieces (`0` = targets only, `1` = all pairs).
- `spatial_focus`: blend from targeting the largest colliding piece (`0`) to targeting a local colliding cluster (`1`).
- `jitter_ratio`: random displacement applied to targeted pieces, scaled by piece size.
- `freeze_frac`: fraction of soft-kick relaxation steps during which targeted pieces stay immobile.

The goal is to pick and adapt these 6 kick parameters from problem geometry and search state so the solver reaches higher packing density than unmodified Sparrow at equal wall time from a cold start (`t = 0`).

## Latest Results

All measurements below compare candidate configs against default `swap` on the same `vendor/sparrow-strategy` binary across balanced CPU-core slots, with geometric overlap checks (`< 1e-6`) on every output layout. Density gains are reported in packing-density percentage points (`pts`). Full logs live in `journal/experiments.md` and `journal/journal.md`.

- **Discrete soft-kick screening (`Exp_SoftV2`, 30 Nov 2026, 466 runs):** On saved 2-minute and 20-minute layouts of `gardeyn4`, `swim`, and `shirts`, aggressive soft kicks beat default `swap` on `swim` (`+0.343` pts) and `gardeyn4` (`+0.101` pts) but failed to repair kicks on tight instances like `shirts` (`-0.011` pts), where gentler kicks gained `+0.142` pts.
- **Continuous 6D kick sweep (`Exp_SoftSurface1`, 3 Dec 2026, 511 runs):** Scaling strip squeeze by remaining headroom (`1 - density`) resolved the zero-repair failure on `shirts` (`0.82%–1.26%` repair vs. `0.41%` for `swap`). Across 20 configurations (4 reference anchors and 16 Sobol points), the top configuration (`sobol_06`) beat default `swap` on fresh seeds from saved 2-minute layouts by **`+0.347` pts** (`95% CI [+0.130, +0.588]`, 44 wins / 12 losses across 60 pairs), with gains on all three benchmarks (`gardeyn4 +0.598`, `swim +0.382`, `shirts +0.060`). Fitted linear slopes still differed strongly by benchmark (pooled leave-one-out `R^2 = -0.283`, with opposite `squeeze_scale` signs on `gardeyn4` vs. `shirts`). That split motivates per-problem parameter selection over a single fixed setting.
- **Cold-start validation (`Exp_ColdSignal1`, 3 Dec 2026, 32 runs):** On `gardeyn4` starting from scratch (`t = 0`, 240 s exploration + 60 s compression, 16 paired seeds), `sobol_06` matched default `swap`'s throughput (`1.767` vs. `1.730 M evals/s`) and raised mean final density from **`77.576%`** to **`78.304%`**, a paired gain of **`+0.728` pts** (Student-`t` 95% CI **`[+0.205, +1.252]`**, 13 wins / 3 losses, Wilcoxon `p = 0.0131`, `3.18%` less wasted area). `sobol_06` led from minute 1 and widened its lead during compression.

## Next Steps

1. **Multi-problem 6D mapping and feature selector (`Exp_FeatureMap1`):** Sweep the 6D space from cold start across 10 benchmark problems with low feature collinearity (`570` runs), test which static polygon features correlate with effective kick directions, and fit a leave-one-problem-out `RidgeCV` selector. Then evaluate that selector against default `swap`, `sobol_06`, and the best fixed mapping configuration on 4 unseen benchmarks (`128` runs).
2. **Full 20-minute cold-start benchmark (`Exp_Benchmark1`):** Compare the selected configuration or feature selector against unmodified Sparrow under Sparrow's standard 20-minute protocol (`960 s` exploration + `240 s` compression, at least 8 benchmarks x 12 seeds).
3. **Online kick-time adaptation:** Combine the problem-geometry prior with low-cost updates at kick time (~0.13–0.32 kicks/s) driven by overlap-repair outcomes. The longer-term target is a small learned kick controller.

## Repository Layout

- `nesting/`: Python experiment harnesses and utilities:
  - Core modules: `geometry.py` (overlap and density verification), `logs.py` (Sparrow stdout parsing and paired stats), `runner.py` (CPU-pinned parallel runner with JSONL resume), `instance_features.py` (static problem and layout geometry features), and `surface_space.py` (extensible N-D strategy space, Sobol sampler, and surrogate fits).
  - Experiment suites: `strategy_suite.py` (discrete kicks), `surface_suite.py` (6D warm-start sweep), `cold_benchmark.py` (paired cold-start runner), and `feature_map_suite.py` (multi-problem mapping and feature selector).
- `tests/`: Unit tests covering geometry checks, log parsing, job scheduling, feature extraction, surrogate fits, and experiment statistics.
- `journal/`: Experiment summaries (`experiments.md`), chronological one-line log (`journal.md`), and open ideas (`ideas.md`).
- `sparrow/`: Upstream Sparrow source reference. Modified Sparrow source/binaries (`vendor/`), benchmark inputs (`data/`), raw run artifacts (`runs/`), and papers (`papers/`) are gitignored.

## Development

Requires Python 3.14+ and `uv`. Install dependencies with `uv sync`, then run the checks:

```bash
uv run ruff format .
uv run ruff check .
uv run pyright .
uv run pytest
```

Each experiment suite in `nesting/` also exposes a `--trial` smoke-test flag (for example, `uv run python -m nesting.feature_map_suite --trial`), provided `vendor/sparrow-strategy` and `data/sparrow/input/` are present locally.
