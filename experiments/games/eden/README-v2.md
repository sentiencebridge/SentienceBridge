# Eden V2: communication and non-stationarity
Separate branch; V1 files unchanged. Python standard library only.

- Five resource sources relocate to disjoint cells at turns 36 and 72 (unless already terminated). Terrain is immutable. No global relocation announcement to agents.
- An agent can attach at most one directly observed source/floor coordinate to its normal action. The host creates a timestamped factual message; no arbitrary strings, commands, tools or hidden map. Only the other agent receives it. Latest message expires after 12 turns; direct observation supersedes relayed beliefs. Communication does not consume an extra turn, so bandwidth is bounded but not priced.
- Adaptive planner expires source beliefs older than 24 turns and revisits stale regions. Same planner in communication/no-communication arms.
- V2 SQLite journal replays observations, messages and actions; V1 databases are not migrated. Q table is saved and reloaded from a temporary, bounded JSON checkpoint with atomic replace. Separate world and policy persistence; no remote uploads, no policy checkpoint published.
- Matched Q policies: 160 static training worlds then 160 more static or changing worlds. Fresh held seeds 11000–11063; eight policies in two conditions. No updates during evaluation. Q-learning is an approximate local-state immediate post-action bootstrap, not a formal fully observed MDP. Message-selection policy is handwritten, not learned or emergent language.
- Integration contracts: detached cognition and language packets; revision-bound action proposal with current turn and agent; local Ethos-style validation. Actual Cognitive Lab, Genesis and Ethos are NOT invoked. No external side effects. No pain, mortality, threat or real-world autonomy. Pause remains host-controlled.
- Known limitations: same map topology; fixed change schedule; trusted simulator and local files; journal not tamper-proof; no genuine communication learning or subjective experience claim.
- Research: Foerster et al. 2016 https://proceedings.neurips.cc/paper/2016/hash/c7635bfd99248a2cdef8249ef7bfbef4-Abstract.html ; Xie et al. 2021 https://proceedings.mlr.press/v139/xie21c.html ; continual learning https://www.nature.com/articles/s41586-024-07711-7 ; PettingZoo AEC https://pettingzoo.farama.org/main/api/aec/ ; Leike et al. 2017 https://arxiv.org/abs/1711.09883 .

Run from this directory: python -m unittest -v test_eden_v1 test_eden_v2 ; python benchmark_v2.py .
