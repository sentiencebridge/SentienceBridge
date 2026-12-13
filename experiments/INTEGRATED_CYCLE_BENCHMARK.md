# Controlled multi-cycle cognitive benchmark v1

80 fixed synthetic episodes, 8 families, 10 mirrored positive/negative cases per family, six cycles per episode (480 paired predictions). This is a diagnostic fixture set, not independent held-out real-world evidence; within a family, cases share a template.

Both arms receive identical accumulated source-attributed observations and use the same deterministic evidence assessment. The frozen control never updates confidence (0.5) and never proposes research. The integrated arm uses the existing stateful cycle, receives only the previous cycle's external label, updates its Beta(1,1) reliability model, and may propose one new question. Neither executes questions. State resets for each episode. No current labels, credibility flags or hidden world conditions are supplied to inference. The current rule cannot authenticate sources, recognize supersession or distinguish stale evidence. This tests those limitations, not an oracle-enabled treatment.

Scoring: exact match against a separately authored current-credible-evidence assessment, Brier score for predicting exact correctness, decisive coverage and correctness conditional on known binary simulated truth, false and unsupported commitments, and question counts. Hidden credibility and changing conditions can be unidentifiable from supplied observations: scores diagnose missing input/mechanisms rather than implying a model could deduce hidden truth. Report each family separately, all raw predictions, and both successes and failures. No claim that calibration improves answer accuracy, that a question is useful, or that synthetic success transfers to live Cognitive Lab. No production data, network queries, worker mutations, or Genesis changes.

Run: node --test experiments/integrated-cycle-benchmark.test.mjs
Then: node experiments/integrated-cycle-benchmark-run.mjs /tmp/cognitive-benchmark
