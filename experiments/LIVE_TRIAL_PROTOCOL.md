# Owner-controlled Cognitive Lab trial: privacy-preserving preparation

The live Supabase owner endpoints remain JWT protected. This branch does not invoke them, change authentication, or read production memory.

## Required before a real trial
1. Resolve Observatory SB-012 (hidden reasoning panel) and confirm the actual owner-only response shape in an authenticated session.
2. Have the owner authorize a bounded read-only export or use a secure local evaluation workflow. Never commit access tokens, raw private messages, prompts, responses, memory contents, or identifiers to GitHub.
3. Independently grade outcomes **before** running the self-model. A model's own answer is not ground truth.
4. Export only sanitized records: `{id, capability, correct}`. IDs must be pseudonymous. Order records chronologically, freeze a training prefix, and never reveal held-out labels to the predictor.
5. Run `evaluateGradedOutcomes(records,{trainingCount})` offline and compare Brier scores with a frozen neutral control. This tests calibration on supplied records, not live autonomous learning.
6. Use a separate preregistered controlled experiment for causal claims about improved answers. Do not connect feedback to the autonomous worker without explicit review and permission.

## Limitations
Small samples, changing task difficulty, category imbalance, grading bias and distribution shift can all confound conclusions. A lower Brier score does not establish consciousness or general intelligence.
