# TinyStories training experiment

Research: Eldan & Li (2023), *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* https://arxiv.org/abs/2305.07759

Source dataset: https://huggingface.co/datasets/roneneldan/TinyStories (CDLA-Sharing-1.0; check terms before redistribution).

The model architecture and weights are Genesis's own, initialized randomly. The dataset was generated with other language models; using it does **not** mean Genesis uses their weights.

## Run on a computer or cloud runner

```bash
python -m pip install torch datasets
python genesis/prepare_tinystories.py --train-stories 2000 --val-stories 200
python genesis/train.py --data genesis/data/train.txt --val-data genesis/data/validation.txt --steps 1000 --batch 8 --context 64 --out genesis/data/genesis-tinystories.pt
python genesis/generate.py --checkpoint genesis/data/genesis-tinystories.pt --prompt "Once upon a time" --tokens 120
```

Do not assume 1,000 CPU steps will yield coherent stories. Log validation loss and qualitative samples, and compare with an n-gram baseline. Increase training only after measuring runtime and cost.

**Data leakage cautions:** Separate official source splits, exact-hash deduplication, and avoid selecting model settings based on a final test set. Exact hashing does not remove near-duplicates. The subset is selected in deterministic streaming order, but upstream dataset revisions can change it; preserve the generated manifest. Do not upload training text or checkpoints to the public website.

**Status:** This file describes a runnable experiment. It is not proof that the full TinyStories run has completed.
