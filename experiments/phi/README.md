# Project PHI (Φ)
Independent experimental branch. V1 compares randomized golden-ratio sampling with equal-count pseudorandom, shifted-grid and one-dimensional Sobol points on synthetic probabilistic integration. Exact conditional probabilities provide expected excess Brier error; observed Brier is reported separately. Four seeds, four function families, four budgets; no tuning on evaluation cases. The 1D shifted grid is deliberately a strong control. Results are not Omega's Brier benchmark.

A second experiment compares Fibonacci lag probes against recent, uniform, geometric and random probes at an equal budget of 12 records. Four independent synthetic history distributions, 128 events per query. Exact last-event identity, stale retrieval and abstention are distinct. Full history is only the label oracle. No Eden checkpoint is changed. Sparse probing is not a full memory architecture; do not promote based on this toy benchmark.

References:
- Schretter et al., Golden Ratio Sequences for Low-Discrepancy Sampling, https://doi.org/10.1080/2165347X.2012.679555
- Quasi-Monte Carlo Methods: What, Why, and How? https://arxiv.org/abs/2502.03644
- SciPy QMC reference https://docs.scipy.org/doc/scipy/reference/stats.qmc.html
- Deep Reinforcement Learning with Time-Scale Invariant Memory https://mdrkabir.github.io/DRL-Time-Scale-Invariant-Memory/

Next: confirm on multidimensional probability integration, build matched-budget learned memory retrieval with temporal buckets, compare recurrence generalization against arithmetic and geometric rules, audit Fibonacci search only on suitable unimodal objectives, and add procedural botanical patterns to Hestia in isolated simulation.

CPU-only, synthetic data, no network at runtime, no production changes, no authority, no private-memory ingestion, no checkpoint promotion.
