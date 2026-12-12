"""V31: persistent queries and supervised recipient-role pointer routing."""
import torch
from torch import nn
from torch.nn import functional as F
from pointer_model_v23 import PointerGenesis

class RoleQuestionGenesis(PointerGenesis):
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
        self.question_encoder=nn.Linear(c.width,c.width)
        self.query_norm=nn.LayerNorm(c.width)
        self.query_classifier=nn.Linear(c.width,8)
        self.route_strength=nn.Parameter(torch.tensor(0.0))
        self.boundary_id=None
        self.end_question_id=None
        self.question_vector=None
        self.pointer_attention=None
        self.question_start=None
        self.route_scale=0.0
        self.role_query=nn.Linear(c.width,c.width,bias=False)
        self.role_key=nn.Linear(c.width,c.width,bias=False)
        self.role_strength=nn.Parameter(torch.tensor(0.0))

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
        # The question is bracketed by explicit special tokens, supplied by the
        # input formatter, not by an answer or object extractor.
        assert self.boundary_id is not None and self.end_question_id is not None
        start=tokens.eq(self.boundary_id).long().cumsum(1)
        end=tokens.eq(self.end_question_id).long().cumsum(1)
        active=(start>end)&tokens.ne(self.boundary_id)
        emb=self.question_encoder(self.tokens(tokens))
        weights=active.to(emb.dtype).unsqueeze(-1)
        q=self.query_norm((emb*weights).cumsum(1)/weights.cumsum(1).clamp_min(1))
        self.query_logits=self.query_classifier(q)
        available=start.gt(0).unsqueeze(-1)
        q=q*available
        # Freeze the pooled question vector after the end marker, including during decoding.
        self.question_vector=q
        e_scores=self.evidence_q(q) @ self.evidence_k(h).transpose(-1,-2) / self.config.width**.5
        e_log=F.log_softmax(e_scores.masked_fill(future,float('-inf')),dim=-1)
        self.evidence_attention=e_log
        h=h+available*self.evidence_out(e_log.exp() @ self.evidence_v(h))
        vocab=F.log_softmax(self.head(h),dim=-1)
        scores=self.copy_query(h) @ self.copy_key(h).transpose(-1,-2) / self.config.width**.5
        scores=scores+self.route_strength*available*e_log.masked_fill(future,0)
        # Learn which token within evidence is the current owner; query remains fixed.
        role_scores=self.role_query(q) @ self.role_key(h).transpose(-1,-2) / self.config.width**.5
        self.role_attention=F.log_softmax((role_scores+e_log).masked_fill(future,float('-inf')),dim=-1)
        scores=scores+self.role_strength*available*self.role_attention.masked_fill(future,0)
        future=torch.ones(t,t,device=tokens.device,dtype=torch.bool).triu(1)
        attn=F.softmax(scores.masked_fill(future,float('-inf')),dim=-1)
        self.pointer_attention=attn
        copy=torch.zeros_like(vocab).scatter_add(-1,tokens[:,None,:].expand(b,t,t),attn)
        gate=self.copy_gate(h)
        logp=torch.logaddexp(F.logsigmoid(-gate)+vocab,F.logsigmoid(gate)+copy.clamp_min(1e-30).log())
        loss=None if targets is None else F.nll_loss(logp.reshape(-1,logp.size(-1)),targets.reshape(-1))
        return logp,loss

    def restore_question(self,state):
        result=self.load_state_dict(state,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys)=={'role_query.weight','role_key.weight','role_strength'}
