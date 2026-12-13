"""V129 context gate for ambiguous status words. Separate learned binary gate; frozen V128b semantics.
Synthetic positive and negative sentence families, held-out templates. No open-domain claims."""
import sys,json,pathlib,torch,re,random
from torch import nn
from torch.nn import functional as F
import semantic_v126 as v
from semantic_overlap_v128b import GROUPS,WORDS,mapping
from frozen_lexical_v116 import digest
from raw_memory_v122b import Encoder,vec
from entity_attention_v125 import Attention,Memory,Response
POS=['mark {e} as {w}','{e} is {w}','change {e} to {w}','record {e} as {w}','{e} has become {w}','please mark {e} as {w}','{e} became {w}','set {e} as {w}']
NEG=['the word {w} appears near {e}','spell {w} for {e}','tell {e} a story about {w}','{e} quoted the word {w}','{e} mentioned the word {w}','write the word {w} near {e}']
TESTPOS=['kindly record {e} as {w}','{e} has now become {w}','please change {e} to {w}']
TESTNEG=['{e} repeated the word {w}','can you spell {w} for {e}','tell a tale about {w} to {e}']
def feature(q):
 return vec(' '.join('statusword' if w in WORDS else 'slotname' if w in v.NAMES else w for w in re.findall('[a-z0-9]+',q.lower())))
def dataset(forms,words):
 return torch.stack([feature(f.format(e=e,w=w)) for f in forms for w in words for e in v.NAMES])
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True);original=v.parse;v.SYN=GROUPS
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+129);p=next(pathlib.Path(root).rglob(f'v128b-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  emb=nn.Embedding(len(WORDS),24);emb.load_state_dict(ck['embedding']);head=nn.Linear(24,ck['context_head']['weight'].shape[0]);head.load_state_dict(ck['context_head']);mp=mapping((emb,head),'distribution')
  enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();att=Attention();att.load_state_dict(ck['attention']);att.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval();dec=Response();dec.load_state_dict(ck['response']);dec.eval()
  train=[w for g in GROUPS for w in g[:2]];held=[w for g in GROUPS for w in g[2:]];a=dataset(POS,train);b=dataset(NEG,train);x=torch.cat((a,b));y=torch.cat((torch.ones(len(a)),torch.zeros(len(b)))).long();gate=nn.Sequential(nn.Linear(512,32),nn.Tanh(),nn.Linear(32,2));opt=torch.optim.AdamW(gate.parameters(),lr=.01)
  for _ in range(250):
   loss=F.cross_entropy(gate(x),y);opt.zero_grad();loss.backward();opt.step()
  gate.eval()
  def parse(m,q,guard):
   ts=re.findall('[a-z0-9]+',q.lower());count=sum(w in mp for w in ts)
   if count>1:return None
   if guard and count==1 and int(gate(feature(q)[None]).argmax(-1))!=1:return None
   return original(m,' '.join(mp.get(w,w) for w in ts))
  scores={}
  with torch.no_grad():
   for name,guard in [('baseline',False),('context_gate',True)]:
    v.parse=lambda m,q:parse(m,q,guard)
    good=bad=0
    for w in held:
     for e in v.NAMES:
      for f in TESTPOS:good+=int(parse(enc,f.format(e=e,w=w),guard) is not None)
      for f in TESTNEG:bad+=int(parse(enc,f.format(e=e,w=w),guard) is not None)
    scores[name]=dict(positive_accepted=good,positive_total=len(held)*4*len(TESTPOS),negative_accepted=bad,negative_total=len(held)*4*len(TESTNEG),dialogue=v.evaluate(enc,att,mem,dec,seed+729000))
  assert digest(p)==h
  print(json.dumps(dict(protocol='genesis-v129b-context-gate',seed=seed,scores=scores,authority=False,caveat='Curated synthetic contexts; known roster and 24 status words; tests acceptance rather than unrestricted word-sense understanding.')),flush=True)
  torch.save(dict(**ck,gate=gate.state_dict()),dest/f'v129b-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
