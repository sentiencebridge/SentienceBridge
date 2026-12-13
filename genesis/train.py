"""Small byte-level proof-of-learning. No network access or paid GPU required."""
import argparse
import json
import random
from pathlib import Path
import torch
from model import Genesis, Config

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="genesis/sample.txt")
    p.add_argument("--val-data", default=None, help="Independent held-out text file")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--context", type=int, default=64)
    p.add_argument("--out", default="genesis/checkpoint.pt")
    args = p.parse_args()
    random.seed(42)
    torch.manual_seed(42)
    raw = Path(args.data).read_bytes()
    if len(raw) < args.context + 10:
        raise ValueError("Dataset too short for context")
    if args.val_data:
        train_bytes = raw
        val_bytes = Path(args.val_data).read_bytes()
    else:
        split = int(len(raw) * .9)
        train_bytes, val_bytes = raw[:split], raw[split:]
    train = torch.tensor(list(train_bytes), dtype=torch.long)
    val = torch.tensor(list(val_bytes), dtype=torch.long)
    if len(train) <= args.context:
        raise ValueError("Training partition too short")
    if len(val) <= args.context:
        raise ValueError("Validation partition too short; use more text or smaller context")
    cfg = Config(context=args.context)
    model = Genesis(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    def batch(data):
        idx = torch.randint(0, len(data) - args.context, (args.batch,))
        x = torch.stack([data[i:i+args.context] for i in idx])
        y = torch.stack([data[i+1:i+args.context+1] for i in idx])
        return x, y
    @torch.no_grad()
    def evaluate():
        model.eval()
        values = []
        for _ in range(8):
            x, y = batch(val)
            values.append(model(x, y)[1].item())
        model.train()
        return sum(values) / len(values)
    initial = evaluate()
    for step in range(args.steps):
        x, y = batch(train)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 25 == 0:
            print(json.dumps({"step": step+1, "train_loss": round(loss.item(), 4)}))
    final = evaluate()
    print(json.dumps({"initial_val_loss": round(initial, 4), "final_val_loss": round(final, 4),
                      "val_source": args.val_data or "tail_split",
                      "parameters": sum(p.numel() for p in model.parameters())}))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": vars(cfg), "steps": args.steps,
                "initial_val_loss": initial, "final_val_loss": final}, out)
    print("Saved checkpoint:", out)

if __name__ == "__main__":
    main()
