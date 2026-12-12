"""Genesis: a decoder-only transformer initialized entirely from scratch."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class Config:
    vocab_size: int = 256
    context: int = 128
    layers: int = 4
    heads: int = 4
    width: int = 128
    dropout: float = 0.1

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.width)
        self.attn = nn.MultiheadAttention(c.width, c.heads, dropout=c.dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(c.width)
        self.ff = nn.Sequential(nn.Linear(c.width, 4*c.width), nn.GELU(),
                                nn.Linear(4*c.width, c.width), nn.Dropout(c.dropout))
    def forward(self, x):
        t = x.size(1)
        mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        y = self.norm1(x)
        x = x + self.attn(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + self.ff(self.norm2(x))

class Genesis(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.config = c
        self.tokens = nn.Embedding(c.vocab_size, c.width)
        self.positions = nn.Embedding(c.context, c.width)
        self.blocks = nn.Sequential(*(Block(c) for _ in range(c.layers)))
        self.norm = nn.LayerNorm(c.width)
        self.head = nn.Linear(c.width, c.vocab_size, bias=False)
        self.head.weight = self.tokens.weight
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
    def forward(self, tokens, targets=None):
        b, t = tokens.shape
        if t > self.config.context:
            raise ValueError("Sequence exceeds context length")
        positions = torch.arange(t, device=tokens.device)
        x = self.tokens(tokens) + self.positions(positions)
        logits = self.head(self.norm(self.blocks(x)))
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
    @torch.no_grad()
    def generate(self, prompt, steps=80, temperature=0.8):
        self.eval()
        for _ in range(steps):
            logits, _ = self(prompt[:, -self.config.context:])
            probs = F.softmax(logits[:, -1] / max(temperature, 1e-5), dim=-1)
            prompt = torch.cat((prompt, torch.multinomial(probs, 1)), dim=1)
        return prompt
