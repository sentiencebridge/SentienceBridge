# Eden V3 Locked Phrase-Family Test Set

This file documents the sealed evaluation contract for the 48-case set in `v3_locked_phrase_family_test.json`.

## Purpose

Determine whether the frozen V43 extractor can classify event type (start / change / observation) across phrase families that were never present in training templates or the original six diagnostic paraphrases.

## Phrase families used

The families were authored before any template expansion or rewrite-layer development on the V3 branch.

- **unseen_start_01 / unseen_start_02**: establishment language that does not use the canonical start verbs (started, arrived, initial).
- **unseen_change_01 / unseen_change_02**: modification language that does not use the canonical change verbs (changed, transferred, updated).
- **unseen_observation_01 / unseen_observation_02**: observation language that does not use the canonical observation verbs (observed, noticed, saw).
- **negative_***: missing entity/value, explicit negation, competing interpretations, or location mentions with no event asserted.

## Rules

1. This set must not be used to choose templates, rewrite rules, thresholds, or model parameters.
2. Labels were assigned before evaluation.
3. The original six V2 paraphrases remain development diagnostics only.
4. Evaluation scripts must treat this file as read-only.
5. Results must report operation, entity, and value accuracy separately, plus abstention metrics for the negative group.

## SHA-256 of the locked set

Record the hash of `v3_locked_phrase_family_test.json` at the time of first evaluation. Any later modification invalidates prior results.

## Sequence

1. Lock and hash this set.
2. Template-expansion-only ablation (separate experimental checkpoint).
3. Rewrite-only ablation (frozen V43).
4. Compare both against this set and the original diagnostics.
5. Combined experiment only after both individual results are recorded.

V2 and the frozen V43 checkpoints remain untouched.
