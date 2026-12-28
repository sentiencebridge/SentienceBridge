"""V24: causal gated working-memory scan over contextual token representations."""
import torch
from torch import nn
from torch.nn import functional as F
from pointer_model_v23 import PointerGenesis

class MemoryGenesis(PointerGenesis):
    def __init__(self,c):
        super().__init__(c)
        self.memory_write=nn.Linear(c.width,c.width)
        self.memory_gate=nn.Linear(c.width,c.width)
        self.memory_read=nn.Linear(c.width,c.width,bias=False)
        nn.init.zeros_(self.memory_read.weight)

    def forward(self,tokens,targets=None):
        b,t=tokens.shape
        if t>self.config.context:raise ValueError("Sequence exceeds context length")
        h=self.norm(self.blocks(self.tokens(tokens)+self.positions(torch.arange(t,device=tokens.device))))
        # Each channel learns a write/retain decision. Parallel associative scan
        # implements m[i]=retain[i]*m[i-1]+write[i], with zero initial state.
        retain=torch.sigmoid(self.memory_gate(h))
        mem=(1-retain)*torch.tanh(self.memory_write(h))
        stride=1
        while stride<t:
            mem=torch.cat((mem[:,:stride],mem[:,stride:]+retain[:,stride:]*mem[:,:-stride]),dim=1)
            retain=torch.cat((retain[:,:stride],retain[:,stride:]*retain[:,:-stride]),dim=1)
            stride*=2
        h=h+self.memory_read(mem)
        vocab=F.log_softmax(self.head(h),dim=-1)
        scores=self.copy_query(h) @ self.copy_key(h).transpose(-1,-2) / self.config.width**.5
        future=torch.ones(t,t,device=tokens.device,dtype=torch.bool).triu(1)
        attn=F.softmax(scores.masked_fill(future,float('-inf')),dim=-1)
        copy=torch.zeros_like(vocab).scatter_add(-1,tokens[:,None,:].expand(b,t,t),attn)
        gate=self.copy_gate(h)
        logp=torch.logaddexp(F.logsigmoid(-gate)+vocab,F.logsigmoid(gate)+copy.clamp_min(1e-30).log())
        loss=None if targets is None else F.nll_loss(logp.reshape(-1,logp.size(-1)),targets.reshape(-1))
        return logp,loss

    def restore_pointer(self,state):
        result=self.load_state_dict(state,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys)=={'memory_write.weight','memory_write.bias','memory_gate.weight','memory_gate.bias','memory_read.weight'}
