"""Fast CPU checks for causal continuation and checkpoint compatibility."""
import torch
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from continuation_model_v40 import ContinuationGenesis

torch.manual_seed(40)
cfg=Config(vocab_size=64,context=32,layers=1,heads=2,width=16,dropout=0.)
base=ContinuationGenesis(cfg).eval()
m=SpanGateGenesis(cfg).eval()
m.restore_v40(base.state_dict())
for net in (base,m):
    net.boundary_id=62
    net.end_question_id=63
x=torch.tensor([[8,10,11,12,62,14,63,18,10,11,12,20]])
with torch.no_grad():
    a,_=base(x);b,_=m(x)
    assert torch.allclose(b.exp().sum(-1),torch.ones_like(b[...,0]),atol=1e-5)
    assert torch.allclose(a,b,atol=1e-5)
    m.span_gate.weight.normal_(0,.05)
    b,_=m(x)
    assert m.continuation_attention[0,8,2]>0
    assert m.continuation_attention[0,8,9]==0
    assert m.continuation_weight[0,:6].count_nonzero()==0
    z=x.clone();z[:,10:]=torch.tensor([[24,25]])
    c,_=m(z)
    assert torch.allclose(b[:,:10],c[:,:10],atol=1e-5)
    story=torch.tensor([[8,10,11,12]])
    a,_=base(story);b,_=m(story)
    assert torch.allclose(a,b,atol=1e-5)
m.train()
_,loss=m(x,x)
loss.backward()
assert torch.isfinite(loss)
assert torch.isfinite(m.continuation_gate.weight.grad).all()
assert torch.isfinite(m.span_gate.weight.grad).all()
print('V41 causal source-conditioned gate, exact initialization, normalization and gradients passed',flush=True)
