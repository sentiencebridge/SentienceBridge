# Project Eden V1 — experimental embodied AI environment

## Scope
Separate from Signal Garden and production. Two abstract agents share the task of collecting and delivering eight renewable energy seeds in a 7 × 7 world. Resource collection is not a survival requirement; no pain, mortality, punishment narrative, reproduction or unrestricted actions. No LLM, Genesis or Cognitive Lab is connected yet.

## Reproduction (Python 3.11, standard library only)
From this directory:
```sh
python -m unittest -v test_eden_v1
python benchmark_v1.py
```

## Contract
- Host constructs World(seed) or Session(trusted_local_path, seed). The 120-action budget is fixed.
- Each agent receives a JSON-safe observation: own position, cargo, current tick, visible tiles within Manhattan radius two and visible peers. Tile positions are absolute, not a global terrain dump. Walls do not occlude this sensor.
- Agents propose one exact action from north/east/south/west/collect/deliver/wait. The host validates turn order and allowlist. Collisions and invalid resource operations do not mutate position or inventory. Only simulated rewards exist.
- Session stores pre-action observations and outcomes in local SQLite. A new process can restore world state and agent-specific remembered tiles by replaying recorded actions. Host may pause/resume; the database rejects stale concurrent writes. This is trusted local persistence, not tamper-proof security or a sandbox for arbitrary untrusted Python.
- Integration plan: Cognitive Lab receives observation and memory summaries and proposes an enum; Genesis translates bounded observations and questions without gaining authority; Ethos adds an independent review layer before the existing host gate. No adapters to live services, network, secrets or tools yet.
- Policy evaluation: 160 tabular Q training episodes, 32 held seeds, same map distribution and budget across policies. Reactive vs memory uses the same planner; random and untrained Q are controls. Report deliveries, successes, blocked moves and per-agent contributions. Q-learning approximates partial observations and uses immediate post-action bootstrap, not an exact fully observed Markov model. No trained checkpoint is uploaded.
- No proof of consciousness, subjective experience, social behavior or emergence. Future work: robust cooperation tests, communication, memory retrieval ablations, separate policy checkpoint format and a read-only visualization.

## Research reviewed before implementation
- Chevalier-Boisvert et al. (2023), MiniGrid & MiniWorld: https://proceedings.neurips.cc/paper_files/paper/2023/hash/e8916198466e8ef218a2185a491b49fa-Abstract.html
- Terry et al. (2021), PettingZoo sequential-agent interface: https://pettingzoo.farama.org/api/aec/
- Sutton & Barto (2018), Reinforcement Learning: An Introduction, 2nd ed.: https://mitpress.mit.edu/9780262039246/reinforcement-learning/
- Epstein & Axtell (1996), Growing Artificial Societies: https://www.brookings.edu/books/growing-artificial-societies/
- Park et al. (2023), Generative Agents: https://arxiv.org/abs/2304.03442
- Baker et al. (2019), Emergent Tool Use: https://arxiv.org/abs/1909.07528
- Leike et al. (2017), safety gridworlds: https://deepmind.google/blog/specifying-ai-safety-problems-in-simple-environments/
- Gymnasium environment termination and truncation API: https://gymnasium.farama.org/main/api/env/

These are design inspirations, not claims of equivalent performance or formal API compliance.
