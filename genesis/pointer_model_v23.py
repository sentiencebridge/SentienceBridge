"""Experimental causal pointer-generator head for Genesis; preserves original backbone."""
import torch
from torch import nn
from torch.nn import functional as F
from model import Genesis

class PointerGenesis(Genesis):
    def __init__(self,c):
        super().__init__(c)
        self.copy_query=nn.Linear(c.width,c.width,bias=False)
        self.copy_key=nn.Linear(c.width,c.width,bias=False)
        self.copy_gate=nn.Linear(c.width,1)
        nn.init.constant_(self.copy_gate.bias,-2.0)

    def forward(self,tokens,targets=None):
        b,t=tokens.shape
        if t>self.config.context:raise ValueError("Sequence exceeds context length")
        h=self.norm(self.blocks(self.tokens(tokens)+self.positions(torch.arange(t,device=tokens.device))))
        vocab=F.log_softmax(self.head(h),dim=-1)
        scores=self.copy_query(h) @ self.copy_key(h).transpose(-1,-2) / self.config.width**.5
        future=torch.ones(t,t,device=tokens.device,dtype=torch.bool).triu(1)
        attention=F.softmax(scores.masked_fill(future,float('-inf')),dim=-1)
        copy=torch.zeros_like(vocab).scatter_add(-1,tokens[:,None,:].expand(b,t,t),attention)
        gate=self.copy_gate(h)
        # Stable mixture; clamp only the otherwise zero copy probabilities.
        logp=torch.logaddexp(F.logsigmoid(-gate)+vocab,F.logsigmoid(gate)+copy.clamp_min(1e-30).log())
        loss=None if targets is None else F.nll_loss(logp.reshape(-1,logp.size(-1)),targets.reshape(-1))
        return logp,loss

    def restore_backbone(self,state):
        result=self.load_state_dict(state,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys)=={'copy_query.weight','copy_key.weight','copy_gate.weight','copy_gate.bias'}
