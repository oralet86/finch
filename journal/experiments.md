# Nesting Experiments

Active log of our 2D irregular strip packing experiments on `sparrow` (`vendor/sparrow-src`, commit `67bfaf88`). This file starts at `Exp_SoftV2` (30 Nov 2026). Earlier November runs are summarized one line each in `journal.md`. Full cards and reports live under `runs/exp-*/`.

## Shared setup and rules

- Machine: Ryzen 9 7940HS (8 cores, 16 threads), 62 GB RAM.
- Runner: 4 parallel jobs (`--workers 3` each, pinned to 2 cores via `SHARED_PAIRS`, 6 GB RAM cap) on `vendor/sparrow-strategy` (`simd,only_final_svg`, `-C target-cpu=native`).
- How Sparrow works: it shortens the strip by 0.1% and repairs overlaps by moving one piece at a time. When a repair fails, it takes a failed layout from a pool, applies a kick (by default it swaps two large pieces), and tries to repair again. A final compression phase shrinks in smaller steps.
- Shared layout bank: `runs/nesting-gap/layout-bank/` stores saved layouts from 2-minute (early) and 20-minute (late) normal Sparrow runs. Tests starting from these layouts are fast stand-ins; only cold starts from `t = 0` test full-run performance.
- Checks: both arms share the same binary and balanced CPU slots. Every run must pass geometric overlap (`< 1e-6`) and JSON density parity checks, plus `warm_runs == 0` on cold-start experiments. Any tuned setting is retested on fresh seeds or unseen problems.

---

# Finished experiments

## Exp_SoftV2: Targeted soft kicks vs. swap (30 Nov 2026)

**Question.** After fixing six bugs in our first softness prototype and exposing Sparrow's kick loop via `--strategy-config`, do targeted soft kicks beat default `swap` on saved 2-minute and 20-minute layouts?

**Setup.** `runs/exp-softv2/` (`CARD-softv2.md`, `REPORT-softv2.md`), code `nesting/strategy_suite.py`, 7.74 h (466 runs). First a speed check (`sparrow-simd` vs `sparrow-strategy` default). Next, Stage 1 screened 5 kick variants (`squeeze`, `soft_swap`, `soft_relocate`, `cluster`, `mix_escalate`) against `swap` on `gardeyn4`, `shirts`, and `swim` (5 layouts x 3 seeds, 180 + 5 s; 270 runs). Stage 2 tested the Stage 1 winner (`squeeze`) against `swap` on fresh seeds at 300 + 5 s on the 2-minute bank (60 pairs) and the 20-minute bank (30 pairs).

**Results.** All 466 runs passed validity checks, and the speed check passed (`+0.58%` to `+0.75%`). In Stage 1, results split by problem: `squeeze` led on `swim` (`+0.343`) and `gardeyn4` (`+0.101`) but repaired `0/661` kicks on `shirts` (`-0.011`), where gentler kicks beat `swap` (`cluster +0.142 [+0.024, +0.245]`, W/L `12/3`; `soft_relocate +0.106 [+0.017, +0.185]`). In Stage 2, `squeeze` met the early-bank jump-rate bar (`+0.15 [+0.02, +0.27]`, `0.50` vs `0.35`), with a pooled final difference of `+0.114 [-0.047, +0.272]` (`gardeyn4 +0.303`, `swim +0.098`, `shirts -0.059` with `1/1,483` kicks repaired). On the late bank, `squeeze` stayed ahead at `+0.084 [-0.021, +0.229]` and doubled `swap`'s kick repair rate on `gardeyn4` and `swim`, while still repairing `0/675` on `shirts`.

## Exp_SoftSurface1: 6D continuous kick space (3 Dec 2026)

**Question.** If we replace discrete kick modes with 6 continuous parameters (`softness`, `squeeze_scale`, `leak`, `spatial_focus`, `jitter_ratio`, `freeze_frac`, with squeeze scaled by `1 - density`), can we beat `swap` without breaking tight problems like `shirts`?

**Setup.** `runs/exp-surface1/` (`CARD-surface1.md`, `REPORT-surface1.md`, `feature-surface/`), code `nesting/surface_space.py` and `nesting/surface_suite.py`, 7.64 h (511 runs). Speed check, then Stage 1 mapped 20 points (4 anchors and 16 Sobol points) against `swap` on `gardeyn4`, `swim`, and `shirts` (5 early layouts x 1 seed, 150 + 5 s; 315 runs). Stage 2 confirmed the Stage 1 winner (`sobol_06`) against `swap` on fresh seeds at 300 + 5 s on the early bank (60 pairs) and late bank (30 pairs).

**Results.** All 511 runs passed validity checks, and the speed check passed (`+0.45%` to `+0.56%`). In Stage 1, density scaling fixed `shirts`'s zero-repair failure (`0.82%–1.26%` repair vs `0.41%` for `swap`). The three problems still preferred different directions: pooled nested leave-one-out `R^2` was `-0.283`, whereas per-problem leave-one-out `R^2` was `+0.390` on `shirts` (`rho = +0.611`) and `+0.094` on `gardeyn4` (`rho = +0.502`). Slopes differed by problem: opposite signs on `squeeze_scale` (`gardeyn4 +0.191*` vs `shirts -0.113*`), negative `freeze_frac` on `gardeyn4` (`-0.193*`), and positive `softness` on `shirts` (`+0.036*`). Interior points beat extreme corners (`19/20` beat `swap`), and `sobol_06` (`+0.230`) was chosen for Stage 2. In Stage 2, `sobol_06` beat `swap` on the early bank by **`+0.347 [+0.130, +0.588]`** (W/L `44/12`, `14/15` layouts positive): `gardeyn4 +0.598 [+0.158, +1.197]`, `swim +0.382 [+0.036, +0.851]`, and `shirts +0.060 [-0.192, +0.261]` (W/L `13/6`). On the late bank the mean gain was small (`+0.022 [-0.069, +0.123]`), though kick repair rates rose on all three problems. A follow-up analysis (`feature-surface/`) extracted 35 geometric features across all 23 benchmarks and compared them with Stage 1 slopes; with only 3 problems many features move together, so we need more problems to tell them apart.

## Exp_ColdSignal1: Cold-start test on `gardeyn4` (3 Dec 2026)

**Question.** Does `sobol_06` keep its lead when both arms start from scratch (`t = 0`, 240 s explore + 60 s compress) instead of from saved layouts?

**Setup.** `runs/exp-cold1/` (`CARD-cold1.md`, `REPORT-cold1.md`), code `nesting/cold_benchmark.py`, 40.5 min (32 runs). Tested `gardeyn4` over 16 fresh cold-start seeds (`401–416`), comparing frozen `sobol_06` against default `swap` on the same `sparrow-strategy` binary with balanced CPU-slot assignment.

**Results.** All 32 runs were valid (`warm_runs = 0`, `max_overlap_share = 8.47e-10`), and throughput matched (`1.767` vs `1.730 M evals/s`, `+2.1%`). Passed the pre-registered bar (Outcome A): at 300 s, `sobol_06` averaged **`78.304 ± 0.743%`** against `swap`'s **`77.576 ± 0.618%`**, a paired gain of **`+0.728` pts** (median `+0.628`, Student-`t` 95% CI **`[+0.205, +1.252]`**, W/L `13/3`, Wilcoxon `p = 0.0131`, `0.92%` shorter strip, `3.18%` less waste). Half of the `sobol_06` runs beat the best `swap` run (`78.298%`), and the top `sobol_06` run reached `79.770%`. `sobol_06` led from minute 1 (`+0.362` at 60 s, `+0.578` at 240 s, `+0.728` final), and compression widened the lead (`+0.547` vs `+0.396`). Repaired kicks moved 54% more pieces per repair (`0.179` vs `0.116`) at a similar repair rate (`16.9%` vs `15.5%`).

---

# Planned experiments

## Exp_FeatureMap1: Multi-instance feature mapping and adaptive selector (READY TO RUN)

**Question.** Across 10 diverse problems, which geometric features predict the best directions in the 6D kick space, and does a feature-based selector beat `swap`, `sobol_06`, and Stage 1's best fixed point on 4 unseen problems from a cold start?

**Setup.** `runs/exp-featuremap1/` (`CARD-featuremap1.md`, `LOG-featuremap1.md`, `fmap1-trial.json`), code `nesting/instance_features.py` and `nesting/feature_map_suite.py`, tests `tests/test_instance_features.py` and `tests/test_feature_map.py` (33/33 pytest passing). Budget: 5.18 h planned, 6.0 h hard cap.

- Stage 1 (`fmap1-map`, 3.58 h): 10 de-correlated problems (`gardeyn4, swim, shirts, blaz1, dagli, gardeyn2, gardeyn7, gardeyn9, jakobs2, mao`) x 19 arms (`swap`, `sobol_06`, `anchor_center`, and 16 Resolution-IV points in `[0.15, 0.85]^6`) x 3 seeds (`501–503`) at `72 + 18 = 90 s` cold start (570 runs). Runs 36 pre-registered feature-by-axis correlations with BH-FDR control and fits a leave-one-problem-out `RidgeCV` selector with radial curvature so it can pick interior points.

- Stage 2 (`fmap1-confirm`, 1.60 h): 4 unseen problems (`gardeyn5, shapes1, gardeyn8, trousers`) x 4 arms (`swap`, `sobol_06`, `universal_best`, `feature_selected`) in a balanced `4x4` Latin square x 8 seeds (`601–608`) at `144 + 36 = 180 s` cold start (128 runs).
- Pre-run trial: 8 runs on `gardeyn4` and `gardeyn7` (30 s) passed `8/8` (`max_overlap = 1.29e-14`, `11` repaired and `17` failed kicks parsed) after fixing a GEOS self-touching polygon error on `gardeyn7`.

Launch command:

```bash
MPLCONFIGDIR=/tmp/mpl uv run python -m nesting.feature_map_suite \
  --stage1-deadline-minutes 246.0 \
  --total-deadline-minutes 360.0 \
  > runs/exp-featuremap1/fmap1-run.log 2>&1
```

**Results.** *(pending)*

## Exp_Benchmark1: Full 20-minute cold-start benchmark (Planned)

**Question.** Under the Sparrow authors' 20-minute cold-start protocol (`960 s explore + 240 s compress`), does our frozen method (`FeatureSelector` or the best fixed point from `Exp_FeatureMap1`) beat unmodified Sparrow across standard benchmarks?

**Setup.** At least 8 problems x 2 arms x 12 seeds at 1,200 s (~16 h), with no tuning on benchmark runs.

**Results.** *(pending)*
