# Ideas

One line per idea, dated `[YYYY-MM-DD]`. Experiments and results are in
`experiments.md` and `journal.md`. Citations are from memory unless marked (v);
verify before citing. `[new?]` = no prior work found (not conclusive).

## Moves

- [2026-11-13] push-out chains, partner lists, neighbourhood removal.
- [2026-11-14] control the dial online by repair success rate (one-fifth rule), no network.

## Learning

- [2026-11-14] put the network on the rare kick decision (not the 10 M/s per-piece move) to set the dial. [new?]
- [2026-11-14] network outputs one softness value per piece.
- [2026-11-14] sin/cos encodings of search progress as inputs (dynamic algorithm configuration).
- [2026-11-14] "failed repairs since last improvement" clock as an input; decide by ablation.
- [2026-12-02] self-supervised geometric foundation model (JEPA/masked-cavity + dual-encoder cavity-item fit on synthetic jigsaw and jagua-rs negatives) for global shape-interlocking representations. [new?]
- [2026-12-03] hybrid parameter selection on the N-D kick surface: instance/density prior at start + online adaptation at kick time (~0.13-0.32 kicks/s) over 1-2 active axes (squeeze_scale, freeze_frac) or 2-3 arms using dense post-kick loss ratio + repair feedback.

## Instances

- [2026-11-14] adversary generates instances that stress the solver, under tight limits.
- [2026-11-14] adversary cuts a rectangle (optimum known), paid by the solver's gap. [new?]

## Own solver

- [2026-12-02] async queue: GPU candidate generator + NN ranker -> exact CPU jagua-rs batch across K parallel layouts, with pretrained backbone + online test-time-learning (TTL) head updated from jagua-rs outcomes. [new?]
- [2026-12-02] stochastic/soft collision relaxation (probability or signed-distance/overlap proxy) evaluated in branchless GPU batches as a pre-filter and ranker ahead of exact CPU jagua-rs.

## Reading

- Solvers: Gardeyn et al. 2025 sparrow (v); Imamichi 2009; Umetani & Murakami 2021/22; Nielsen 2007; Elkeran 2013; Sato 2019; Leung 2012; Egeblad 2007; Dowsland 1998; Stoyan & Yaskov 2014; S4R 2026; Lastra-Diaz 2025.
- Learned packing: GeoNest (Du et al. 2026); Lehuger & Henon-Just 2026; GFPack++ (Xue 2024); Wang et al. 2026 Q-learning; Pan, Chen, Lin 2023 (AR2L).
- Learned search: NeuroLS; L2I; Kirby et al. 2021; AILS-II; Silver et al. 2018 residual policy; Santana, Lodi, Vidal 2022; Biedenkapp et al. 2020; Bengio, Lodi, Prouvost 2021.
- Adversarial instances: Wang, Yang, Slumbers et al. 2021; Xin et al. 2021 (GANCO); Zhang et al. 2022 (HAC); Laterre et al. 2018; Zhou et al. 2024; Hart et al. 2024; Geisler et al. 2022; ASP; AdaSolver; ACEvo.
- Planted sets: Wang & Valenzuela 2001; Hopper & Turton; dighe; CG:SHOP 2024.
