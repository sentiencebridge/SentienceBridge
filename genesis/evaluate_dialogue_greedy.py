"""Deterministic held-out dialogue evaluation for Genesis checkpoints."""
import argparse
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Genesis, Config

@torch.no_grad()
def answer(model, tok, prompt, max_tokens=48):
    model.eval()
    ids = tok.encode(prompt).ids
    if not ids:
        raise ValueError("Empty prompt")
    generated = []
    for _ in range(max_tokens):
        x = torch.tensor([ids[-model.config.context:]], dtype=torch.long)
        logits, _ = model(x)
        nxt = int(logits[0, -1].argmax())
        ids.append(nxt)
        generated.append(nxt)
        text = tok.decode(generated)
        if "<end>" in text or "\nHuman:" in text or "\nGenesis:" in text:
            break
    return tok.decode(generated).split("<end>", 1)[0].split("\nHuman:", 1)[0].split("\nGenesis:", 1)[0].strip()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--probes", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = Genesis(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    tok = Tokenizer.from_file(a.tokenizer)
    probes = json.loads(Path(a.probes).read_text())
    results = []
    for probe in probes:
        got = answer(model, tok, probe["prompt"])
        expected = probe["expected"].strip()
        results.append({"prompt": probe["prompt"], "expected": expected,
                        "actual": got, "exact": got.casefold() == expected.casefold()})
    score = sum(x["exact"] for x in results)
    report = {"correct": score, "total": len(results),
              "accuracy": score / len(results), "decoding": "greedy",
              "checkpoint_steps": ck.get("steps"), "results": results}
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"correct": score, "total": len(results),
                      "accuracy": report["accuracy"], "samples": results[:5]}))

if __name__ == "__main__":
    main()
