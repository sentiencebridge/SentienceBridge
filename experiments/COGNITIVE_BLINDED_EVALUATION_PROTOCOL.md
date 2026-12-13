# Cognitive Lab: blinded evaluation protocol (experimental)

This protocol measures **claim-assessment accuracy**, not consciousness, general intelligence, autonomous learning, or performance of the production Cognitive Lab.

## Separation of roles

1. An independent evaluator prepares 50–200 previously unseen, source-attributed cases. Include correct support, contradiction, modal uncertainty, duplicated sources, syndication, ambiguous negation, irrelevant claims, and missing evidence. At least 20% should require abstention. Avoid reusing repository fixtures or their paraphrases.
2. The evaluator privately retains a separate file of expected labels and grading rationales. Never commit labels, case answers, or private submissions to a public repository.
3. Freeze the unlabeled cases before generating predictions. Record a SHA-256 digest of the exact serialized cases, the Git commit, evaluator identity, and date in a private run record. The developer must not tune code or cases after seeing predictions.
4. Run `predictHeldOutCases(cases)` exactly once at the frozen commit. Save both baseline and candidate predictions and a digest. Do not provide labels to the prediction function.
5. The independent evaluator runs `auditHeldOutDataset(cases,labels,{trainingFingerprints})`. Investigate any findings, including semantic overlap that this tool cannot detect.
6. Only after predictions are frozen, run `gradeHeldOutPredictions(predictions,labels)`. Preserve all per-case outcomes, failures and abstentions. Do not discard inconvenient cases.
7. Report baseline and candidate accuracy, unsafe assertion rates, abstention rates, paired case-level differences, dataset composition and uncertainty intervals. Clearly label the benchmark as synthetic or human-authored and disclose any test-set exposure.

## Preregistered go/no-go rule

Do **not** authorize production deployment from this benchmark alone. A candidate qualifies for *further independent review* only if:
- dataset integrity passes, plus manual inspection finds no semantic leakage;
- candidate accuracy improves over baseline by at least 5 percentage points;
- candidate unsafe-assertion rate is no greater than baseline;
- no catastrophic errors on privacy, provenance, or authorization test cases;
- reviewers reproduce the run from the frozen commit and inputs.

A smaller or mixed result is inconclusive; record it without changing the threshold post hoc. This threshold is an experimental decision rule, not a statistical proof of improvement.

## Limits

The current candidate is a deterministic evidence-processing pipeline. It does not call the live AI. Verifier approvals are caller-supplied and not authenticated by the sandbox. The regex-based graph parser is limited. The integrity checker detects exact normalized input overlap only; it cannot prove independent authorship or semantic novelty. A later evaluation must separately test the real Cognitive Lab inference system with owner-approved, privacy-safe data. The live Observatory reasoning-panel bug must be fixed and authenticated access retested before any owner-only integration.
