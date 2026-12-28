# Genesis: research-to-production criteria

## Evidence so far (2026-12-10)
- Pilot (100 train stories, 20 validation stories, 30 steps, context 32): held-out loss 5.5821 -> 3.8142; 830,208 parameters; generated text largely corrupted.
- Extended experiment (1000 train stories, 100 validation stories, 500 steps, context 64): held-out loss 5.6115 -> 2.2472; 834,304 parameters; generated text contained English-like fragments but was not coherent.
- These runs are **not directly comparable** because the corpora and context lengths differ. Neither demonstrates conversational reasoning.
- Evidence: GitHub Actions runs 48542841903 and 48547997804. Checkpoints are Actions artifacts with finite retention; preserve any desired reproducibility outputs before expiry.

## Stage 3
Run the independent-split 3000/200-story, 1500-step experiment in genesis-stage3.yml. Require saved metrics, sample, checkpoint and falling held-out loss. A successful workflow is evidence of execution, not proof of model quality.

## Before any public inference deployment
1. Freeze a stable, deduplicated held-out evaluation set and document its hash.
2. Record repeated-seed loss/perplexity and compare against an n-gram baseline on the same bytes.
3. Evaluate coherent generation across multiple fixed prompts; inspect toxic/unsafe outputs and memorization.
4. Add request authentication, quotas, rate limiting, maximum generation tokens, monitoring, cost ceilings and a kill switch.
5. Deploy an isolated opt-in test endpoint, never replace the existing owner-only Cognitive Lab service without separate authorization.
6. Treat generated claims as untrusted; no autonomous production actions or access to owner secrets.
7. Review TinyStories source license and data redistribution obligations before publishing any dataset or trained artifacts.

## Research
- Eldan and Li, TinyStories (2023): https://arxiv.org/abs/2305.07759
- PyTorch reproducibility: https://docs.pytorch.org/docs/stable/notes/randomness.html
- PyTorch checkpoint loading: https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html
