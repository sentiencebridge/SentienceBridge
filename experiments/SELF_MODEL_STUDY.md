# Cognitive Lab self-model trial — experimental protocol

This is a **synthetic, read-only benchmark**, not evidence of consciousness or proof of learning.

## Hypothesis
A self-model trained only on baseline feedback will improve the accuracy and calibration of predictions on held-out evaluation tasks relative to a frozen, otherwise identical control.

## Protocol
1. Generate the deterministic 60 tasks in `self-model-benchmark.mjs`: 30 baseline, 30 held-out evaluation, each split evenly across supported, unsupported, and conflicting explicit claims.
2. Before revealing answers, capture each system's predicted answer and a numeric confidence between 0 and 1. Record task id, model version, prompt/config hash and run timestamp. Do not provide the `expected` field to the system being evaluated.
3. Score baseline. Allow only the experimental arm to update a separate, versioned self-model from baseline feedback. Freeze the control and all task inputs.
4. On 30 held-out tasks, score **both** arms under identical conditions. Never update either arm during evaluation.
5. Compare answer accuracy, mean Brier score, and category-specific errors; report all raw predictions and confidence values. A positive accuracy change by itself is not causal evidence of a self-model benefit: compare the treatment with the control on the same held-out tasks.
6. Repeat with new, non-template cases and independent seeds before making general claims.

## Safeguards and limitations
- Do not write to production cognitive memory, questionnaire, or autonomous worker.
- Do not use real private memories in committed fixtures or CI logs.
- The synthetic examples test a narrow evidence-classification skill and can be memorized or pattern-matched. They do **not** establish general metacognition, consciousness, autonomous learning, or subjective experience.
- This repository change supplies the benchmark generator, scoring, and tests only. **No Cognitive Lab predictions or experimental outcomes have yet been collected.**
