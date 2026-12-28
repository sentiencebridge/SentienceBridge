"""V26: question-conditioned causal retrieval over contextual working memory."""
import torch
from torch import nn
from torch.nn import functional as F
from pointer_model_v23 import PointerGenesis

class RetrievalGenesis(PointerGenesis):
    def __init__(self,c):
        super().__init__(c)
        self.memory_write=nn.Linear(c.width,c.width)
        self.memory_gate=nn.Linear(c.width,c.width)
        self.memory_read=nn.Linear(c.width,c.width,bias=False)
        nn.init.zeros_(self.memory_read.weight)
        self.retrieve_q=nn.Linear(c.width,c.width,bias=False)
        self.retrieve_k=nn.Linear(c.width,c.width,bias=False)
        self.retrieve_v=nn.Linear(c.width,c.width,bias=False)
        self.retrieve_out=nn.Linear(c.width,c.width,bias=False)
        nn.init.zeros_(self.retrieve_out.weight)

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
        # Each token queries earlier contextual states; answer positions include the question.
        mask=torch.ones(t,t,device=tokens.device,dtype=torch.bool).triu(1)
        keys=self.retrieve_k(h)
        values=self.retrieve_v(h)
        q=self.retrieve_q(h)
        weights=F.softmax((q @ keys.transpose(-1,-2) / self.config.width**.5).masked_fill(mask,float("-inf")),dim=-1)
        h=h+self.retrieve_out(weights @ values)
        vocab=F.log_softmax(self.head(h),dim=-1)
        scores=self.copy_query(h) @ self.copy_key(h).transpose(-1,-2) / self.config.width**.5
        future=torch.ones(t,t,device=tokens.device,dtype=torch.bool).triu(1)
        attn=F.softmax(scores.masked_fill(future,float('-inf')),dim=-1)
        copy=torch.zeros_like(vocab).scatter_add(-1,tokens[:,None,:].expand(b,t,t),attn)
        gate=self.copy_gate(h)
        logp=torch.logaddexp(F.logsigmoid(-gate)+vocab,F.logsigmoid(gate)+copy.clamp_min(1e-30).log())
        loss=None if targets is None else F.nll_loss(logp.reshape(-1,logp.size(-1)),targets.reshape(-1))
        return logp,loss

    def restore_memory(self,state):
        result=self.load_state_dict(state,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys)=={'retrieve_q.weight','retrieve_k.weight','retrieve_v.weight','retrieve_out.weight'}
