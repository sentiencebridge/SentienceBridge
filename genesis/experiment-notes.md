# Genesis experiment log

## Research decisions

- **Initial model:** randomly initialized decoder-only transformer, not pretrained weights.
- **Tokenizer:** reversible byte IDs 0–255 for a minimal reproducible starting point; byte-pair encoding is a future optimization, not necessary for the smoke test.
- **Learning objective:** causal next-byte prediction with cross-entropy and AdamW.
- **Safety:** no owner data, Supabase secrets, or production endpoint integration. Local checkpoints should be treated as trusted-only artifacts.
- **Evidence:** unit tests check tensor shapes, gradients, future-token masking, and actual optimizer updates; the workflow runs a short CPU training job.
- **Known limitations:** the current sample repeats nearly identical sentences, and a tail split of that sample is highly correlated with training data. Falling validation loss on this sample demonstrates fitting repetitive patterns, NOT generalization or language understanding.
- **Next meaningful benchmark:** use a diverse, permissioned corpus, deduplicate at the document level, hold out whole documents, record token counts, loss/perplexity and generated samples, and compare against a simple n-gram baseline.

## References

- PyTorch Transformer API: https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html
- Hugging Face tokenizer overview: https://huggingface.co/docs/transformers/en/tokenizer_summary
- Hugging Face BPE tutorial: https://huggingface.co/learn/llm-course/chapter6/8
