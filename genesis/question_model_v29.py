"""V28 learned evidence routing, supervised only during training."""
import torch
from torch import nn
from torch.nn import functional as F
from pointer_model_v23 import PointerGenesis

class QuestionGenesis(PointerGenesis):
    def __init__(self,c):
        super().__init__(c)
        self.memory_write=nn.Linear(c.width,c.width)
        self.memory_gate=nn.Linear(c.width,c.width)
        self.memory_read=nn.Linear(c.width,c.width,bias=False)
        nn.init.zeros_(self.memory_read.weight)
        self.evidence_q=nn.Linear(c.width,c.width,bias=False)
        self.evidence_k=nn.Linear(c.width,c.width,bias=False)
        self.evidence_v=nn.Linear(c.width,c.width,bias=False)
        self.evidence_out=nn.Linear(c.width,c.width,bias=False)
        nn.init.zeros_(self.evidence_out.weight)
        self.evidence_attention=None
        self.question_encoder=nn.GRU(c.width,c.width,batch_first=True)
        self.question_vector=None
        self.pointer_attention=None
        self.question_start=None
        self.route_scale=0.0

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
        future=torch.ones(t,t,device=tokens.device,dtype=torch.bool).triu(1)
        q,_=self.question_encoder(self.tokens(tokens))
        self.question_vector=q
        e_scores=self.evidence_q(q) @ self.evidence_k(h).transpose(-1,-2) / self.config.width**.5
        e_log=F.log_softmax(e_scores.masked_fill(future,float('-inf')),dim=-1)
        self.evidence_attention=e_log
        h=h+self.evidence_out(e_log.exp() @ self.evidence_v(h))
        vocab=F.log_softmax(self.head(h),dim=-1)
        scores=self.copy_query(h) @ self.copy_key(h).transpose(-1,-2) / self.config.width**.5
        scores=scores+self.route_scale*e_log.masked_fill(future,0)
        future=torch.ones(t,t,device=tokens.device,dtype=torch.bool).triu(1)
        attn=F.softmax(scores.masked_fill(future,float('-inf')),dim=-1)
        self.pointer_attention=attn
        copy=torch.zeros_like(vocab).scatter_add(-1,tokens[:,None,:].expand(b,t,t),attn)
        gate=self.copy_gate(h)
        logp=torch.logaddexp(F.logsigmoid(-gate)+vocab,F.logsigmoid(gate)+copy.clamp_min(1e-30).log())
        loss=None if targets is None else F.nll_loss(logp.reshape(-1,logp.size(-1)),targets.reshape(-1))
        return logp,loss

    def restore_memory(self,state):
        result=self.load_state_dict(state,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys)=={'evidence_q.weight','evidence_k.weight','evidence_v.weight','evidence_out.weight','question_encoder.weight_ih_l0','question_encoder.weight_hh_l0','question_encoder.bias_ih_l0','question_encoder.bias_hh_l0'}
