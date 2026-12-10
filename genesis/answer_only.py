"""Build answer-only next-token labels for Genesis dialogue training.

Requires the tokenizer offsets from the exact text used to create token IDs.
Tokens crossing a question/answer boundary are ignored rather than scored
partially. The <end> marker is included as part of the assistant target.
"""
import re
import torch

ANSWER_RE = re.compile(r"(?m)^Genesis: ?(.*?)(?=\n<end>)", re.DOTALL)

def answer_only_labels(text, tokenizer):
    spans = []
    for match in ANSWER_RE.finditer(text):
        start = match.start(1)
        end_marker = text.find("<end>", match.end(1))
        if end_marker < 0:
            raise ValueError("Missing dialogue end marker")
        spans.append((start, end_marker + len("<end>")))
    if not spans:
        raise ValueError("No Genesis answer spans found")
    encoding = tokenizer.encode(text)
    encoding = tokenizer.encode(text)
    labels = []
    for token_id, (start, end) in zip(encoding.ids, encoding.offsets):
        keep = end > start and any(start >= lo and end <= hi for lo, hi in spans)
        labels.append(token_id if keep else -100)
    if not any(x != -100 for x in labels):
        raise ValueError("No answer tokens survived tokenization")
    return encoding.ids, labels

def sample_answer_batch(ids, labels, context, batch_size):
    """Sample windows containing supervised tokens; targets are shifted by one."""
    if len(ids) != len(labels) or len(ids) <= context:
        raise ValueError("Invalid token arrays or context")
    eligible = [i for i in range(len(ids) - context)
                if any(v != -100 for v in labels[i + 1:i + context + 1])]
    if not eligible:
        raise ValueError("No windows contain answer targets")
    chosen = torch.randint(len(eligible), (batch_size,))
    starts = [eligible[i] for i in chosen.tolist()]
    x = torch.tensor([ids[s:s + context] for s in starts], dtype=torch.long)
    y = torch.tensor([labels[s + 1:s + context + 1] for s in starts], dtype=torch.long)
    return x, y
