# Cognitive Lab Genesis

An **experimental, original, randomly initialized** decoder-only transformer built with PyTorch. No pretrained weights and no model API. This is an isolated research prototype, not the live Observatory engine.

## First experiment

From the repository root:

```bash
python -m pip install torch
python genesis/train.py --steps 100
```

It trains a byte-level next-token model (256 possible byte values), evaluates on a held-out tail of the sample, prints loss, and saves a local checkpoint. **Do not commit checkpoints or private training data.**

The sample is deliberately repetitive and tiny, useful only to test that gradient descent works. It does not demonstrate general language competence, reasoning, consciousness, or robust generalization. Validation data is from the same repetitive template, so it is not an independent benchmark.

## Architecture

4 transformer blocks, 4 heads, width 128, 128-token maximum context by default, learned positional embeddings, causal attention, tied token/output embeddings, GELU feedforward layers, AdamW training. Configuration and training metrics are saved with each checkpoint.

## Next milestones

1. Run tests and a CPU training smoke test in CI.
2. Introduce a properly licensed, diverse training corpus with deduplication, clean train/validation/test splits, and documented provenance.
3. Train and compare a larger tokenizer and transformer on held-out text; log compute, validation loss, and samples.
4. Only after demonstrated capability, add an isolated inference API and integrate behind existing owner authentication. Keep production unchanged until tested.

No Supabase access, secrets, paid resources, or production changes are needed for this prototype.
