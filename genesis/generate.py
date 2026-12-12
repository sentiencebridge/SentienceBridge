"""Generate bytes from a locally trained Genesis checkpoint (trusted files only)."""
import argparse
import torch
from model import Genesis, Config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="genesis/checkpoint.pt")
    parser.add_argument("--prompt", default="Cognitive Lab")
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if not 0 <= args.tokens <= 2048:
        parser.error("--tokens must be between 0 and 2048")
    if args.temperature <= 0:
        parser.error("--temperature must be positive")
    # PyTorch checkpoints should be loaded only from trusted sources.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Genesis(Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    prompt = args.prompt.encode("utf-8")
    if not prompt:
        parser.error("Prompt cannot be empty")
    ids = torch.tensor([list(prompt)], dtype=torch.long)
    result = model.generate(ids, steps=args.tokens, temperature=args.temperature)
    print(bytes(result[0].tolist()).decode("utf-8", errors="replace"))

if __name__ == "__main__":
    main()
