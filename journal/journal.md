# Journal

Keep this file short: one line per experiment, at most 100 characters. Details go in ideas.md.

## 2026-11-10

- Measure test: SDF sees all overlap (rho .97-1), decay 5/7 but breaks feasible; W2 0/7.
- Speed-ups (box broad phase + compile): SDF x11-17, gates same; step 4 est 39h -> 2.3h.
- Run 1 invalid: SDF lets identical items stack (z->0); rerun with pole + 0.03 SDF + G0c.
- Kick oracle v2: kicks learnable 1 step (K3 fails, G4 4/7) but oracle ≈ jitter (G2j 0/7).
- BKS-start slice: kick value mostly gone (held-out gain ~0) except TROUSERS (16-29%).

## 2026-11-13

- sparrow authors' logs: seed sd .26-.93 pts at 20 min; best of 3 runs ≈ 3x time. Gap = lottery.
- sparrow 60 s logs: kick succeeds 15-25 %; 58-92 % of time in failed tries; early abort weak.
- Authors' 1800 layouts: density gap spread along strip; best layouts mostly not alike (9/22).
- sparrow build: nightly+simd+native is x2.25 faster (4.14 vs 1.84 M evals/s); old runs undersold.
- Squeeze-only (no exploration) is 0.2-1.3 pts below full sparrow at 30 s (SWIM, SHIRTS).
- Back-off (longer strip + 1/3/8 swaps), SWIM/SHIRTS/MAO: no cell beats continuation. Weak.
- Combine offline: half-joins leave 11-49 % pieces wrong; shared pairs on 8/22. Pocket: no signal.

## 2026-11-14

- Back-off, 6 instances: no cell beats continuation; more swaps = further moved, less valid.
- Ghost/soft/scramble as built: 90 % of runs invalid (sparrow needs a shorter strip to accept).
- Same moves with +1-2 % strip: valid; end 0.3-1.2 pts short on SHIRTS, MAO, TROUSERS.
- Best cells on fresh seeds: 5 of 6 leads vanish. Gains are rare jumps; 4 seeds tell nothing.
- GARDEYN4 ghost 1 +1 %: +0.15 [-.01,.31] at 90 s (28 seeds), +0.23 [-.20,.60] at 300 s (12).
- Combine halves with sparrow: children valid with slack but 0.4-0.6 pts below better parent.
- Baselines, equal time: stop-early = one long run; 19 squeeze-only starts lose 0.6-2.2 pts.
- Fork: 41 % [19,48] of final spread fixed after 60 s; parent density vs children rho 0.57.
- Pocket rerun, 6 instances: free space near a swap does not predict repair. Dropped.
- Repeat test (20 swaps x 8 seeds, 6 inst): kick decides 14-42 % of first-repair success, not gain.
- Design: follow-up suite (experiments.md part 2); slack alone costs density (report fixed).
- Exp_Distance1: measure fine (control 0.000); +1 % strip alone reshuffles TROUSERS (median .55).
- Exp_Selection1: keep-densest pays on JAKOBS2 only; no room for a learned run picker. Parked.
- Trials: 4 bugs fixed; soft kicks move 15-40x less than swaps; planted check redone.

## 2026-11-15

- LayoutBank1: 95/95 valid; 1200 s means in authors range 6/6; 120->1200 median +0.47.
- Slack1: 216/216 valid; 60 s 90% bar unmet; +0.5 best median/jump; keep 0.005; +0.25 safer.

## 2026-11-16

- Planted1: 42/48 confirmed, 144 cold ok; gap 2.17 (p20), 7.22 (c4), 13.1-14.9 (p40), 16.5 (p80).
- SoftHook1: 56/56 ok; speed +0.09%/+0.00%; start +0.57 vs +0.55; SVGs show soft overlap->sep.
- SoftDose1 screen: 180/180 ok; 0/8 hit swap move (0.005-0.023 vs 0.100); gardeyn4 ramp fails far.
- Samples1: 144/144 ok; fixed {:.3}s bug; 16x-1x +1.71 gardeyn4, +0.44 swim, -0.35 shirts.

## 2026-11-17

- Retry1: 360/360 ok; soft-swap +0.12 at 120 s, +0.08 final (n.s.); late layouts 0; retry=swap.
- Slack1 +0% control: 72/72 ok; slack minus +0%: +0.01, +0.00, -0.07 (n.s.); gain was continuation.

## 2026-11-30

- SoftV2: 466/466 ok; squeeze jr +0.15 [+.02,+.27] early, +.08 late; shirts 0 rep (cluster +.14).

## 2026-12-03

- SoftSurface1: 511/511 ok; sobol_06 +0.35 [+.13,+.59] early (44/12, all 3 inst+), +.02 late.
- ColdSignal1: 32/32 ok (gardeyn4 300s cold); sobol_06 +0.73 [+.20,+1.25], W/L 13/3, p=.013 (A).
