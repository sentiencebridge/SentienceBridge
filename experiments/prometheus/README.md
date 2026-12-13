# Prometheus V1 — reusable concept induction

Research basis: Ellis et al., DreamCoder (https://doi.org/10.1098/rsta.2022.0050). This is a limited symbolic prototype, not a reproduction of DreamCoder's neural wake-sleep algorithm.

- Three seeded corpora of 120 supplied successful synthetic traces, with six finite-domain primitives.
- Mine repeated two/three-operation fragments using a compression-gain heuristic. At most three learned abstractions per seed.
- Independent JavaScript evaluator checks every one of 125 finite input states for each abstraction. The pinned Ethos V117 approval verifier checks ephemeral signatures binding concept ID, scope, digest and expiry. Corrupted tables, digest changes, wrong scopes and expired signatures are rejected.
- Freeze the learned library before generating test tasks. Exclude training-equivalent target programs. Compare primitive-only enumeration, equal-sized random macro library, and learned library on motif recombinations and independently generated random compositions.
- Each search is capped at 2,400 candidates; candidate enumeration counts macro calls as single tokens, and reports expanded primitive steps separately. Eight fit and 16 independent verification examples are used; final correctness is checked exhaustively over 125 states.
- Shared motif distribution is intentionally structured: transfer within a synthetic domain only, not real-world or cross-domain generalization. Search tables are precomputed and candidate-test counts are not end-to-end compute speedups. Training traces are provided, not autonomously discovered. Concepts are tuples of allowlisted operations, never executable generated code.
- No network actions in experiment code, no private memories, no deployment, no secret access, no autonomous authority. CI uses standard CPU runner, 5-minute timeout, read-only contents permission. Artifacts retained 30 days.
- Future integration with Omega and Eden requires separate controlled acceptance tests. No production changes.
