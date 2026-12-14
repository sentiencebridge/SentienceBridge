# Hestia V1 — a home for exploration

Independent experiment founded on the original Eden V1 revision. Hestia is a non-combat virtual environment with a hearth, library, laboratory, art studio and garden. The initial visitor identity is Kronos, but no model is connected in V1. The plaque is an explicitly human-authored invitation, not a system prompt, learned self-model or imposed belief.

## Run
`node --test experiments/hestia/runtime.test.mjs` (Node 20+; no external packages).
From repository root run `python -m http.server 8000` and open http://localhost:8000/experiments/hestia/ in a browser. No production deployment, network service or database connection is configured.

## Scientific direction
- Harnad (1990), The Symbol Grounding Problem: https://doi.org/10.1016/0167-2789(90)90087-6. Pair words with simulated observations, while distinguishing simulation from physical reality.
- Park et al. (2023), Generative Agents: https://arxiv.org/abs/2304.03442. Record observations and investigate later memory retrieval and reflection; behavior is not proof of consciousness.
- Long et al. (2024), Taking AI Welfare Seriously: https://arxiv.org/abs/2411.00986. Precaution under uncertainty; no punishment, enforced relationship or simulated distress objectives.

## Scope
12 hand-curated concepts labeled by epistemic type; five rooms; reversible toy plant experiment; score-free art; simulated daylight; voluntary leaving/return; bounded explicit export and deterministic journal replay. No subjective-state claims, no reward optimization, no real-world observations, no live Eden writes. Candidate memory records require future review and isolation. Journal replay is not cryptographic authentication or durable server-side persistence. Future work: provenance and independent schema validation for actual Eden/Kronos adapter, grounded multi-concept tasks and multi-session experiments, optional independent companion agent with separate identity and memory. No forced attraction, obedience or dependency. Actual model behavior, neural learning and consciousness are not demonstrated by this deterministic prototype.

A full journal never blocks leaving: the exit is a session-only control when storage is exhausted. Export and start a new session before further recorded activity. Candidate memory export replays the complete journal before producing review-required records; it does not authenticate who generated the journal, and a future receiver must assign a unique session identity.
