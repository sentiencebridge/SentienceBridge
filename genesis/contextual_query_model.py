"""Experimental contextual query residual on V41 source-conditioned decoder.
Inspired by explicit span copying (SeqCopyNet, CopyNext).
No span annotation, answer labels or extraction rule at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
from continuation_model_v40 import ContinuationGenesis

class ContextualQueryGenesis(ContinuationGenesis):
    def __init__(self,c):
        super().__init__(c)
        self.span_gate=nn.Linear(3*c.width+1,1)
        nn.init.zeros_(self.span_gate.weight)
        nn.init.zeros_(self.span_gate.bias)
        self.span_residual=None
        self.context_query=nn.Linear(c.width,c.width,bias=False)
        nn.init.zeros_(self.context_query.weight)

    def restore_v40(self,state):
        result=self.load_state_dict(state,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys)=={'span_gate.weight','span_gate.bias'}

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
        # Causal pooled contextual states supplement the original lexical query.
        # The residual is identically zero at initialization. No answer token
        # contributes after the end-of-question marker.
        raw=(emb*weights).cumsum(1)/weights.cumsum(1).clamp_min(1)
        contextual=(h*weights).cumsum(1)/weights.cumsum(1).clamp_min(1)
        q=self.query_norm(raw+self.context_query(contextual))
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
        # Causal transition: at prediction row i, use the ordinary pointer
        # from i-1 (which predicted the actual input token at i). Move its
        # probability to the immediately following source position.
        shifted=F.pad(attn[:,:-1,:-1],(1,0,1,0))
        preceding=F.pad(tokens[:,:-1],(1,0),value=-1)
        match=tokens[:,:,None].eq(preceding[:,None,:])
        # Source positions must precede the question-end marker; no access
        # to generated answer tokens or future tokens. No continuation in stories.
        source_ok=end.eq(0)&tokens.ne(self.boundary_id)&tokens.ne(self.end_question_id)
        valid=match&source_ok[:,None,:]&~future&end.gt(0)[:,:,None]
        shifted=shifted*valid.to(shifted.dtype)
        mass=shifted.sum(-1,keepdim=True)
        continuation=shifted/mass.clamp_min(1e-12)
        self.continuation_attention=continuation
        self.continuation_available=mass.gt(1e-12)
        # Source-conditioned gate: the attended next source token, query
        # and actual decoder state provide a learned boundary signal.
        # Raw matching mass exposes whether normalization inflated weak matches.
        source_context=continuation @ h
        features=torch.cat((h,q,source_context,mass.clamp_min(1e-12).log().clamp(min=-20)/20),dim=-1)
        self.span_residual=self.span_gate(features)
        self.continuation_logit=self.continuation_gate(h)+self.span_residual
        weight=self.continuation_logit.sigmoid()*self.continuation_available
        self.continuation_weight=weight
        cont_vocab=torch.zeros_like(vocab).scatter_add(-1,tokens[:,None,:].expand(b,t,t),continuation)
        # Normalized mixture; zero continuation mass falls back to old model.
        logp=torch.logaddexp(logp+torch.log1p(-weight.clamp_max(1-1e-7)),
                             cont_vocab.clamp_min(1e-30).log()+weight.clamp_min(1e-30).log())
        loss=None if targets is None else F.nll_loss(logp.reshape(-1,logp.size(-1)),targets.reshape(-1))
        return logp,loss

