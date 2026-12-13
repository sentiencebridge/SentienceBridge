"""V130: frozen contextual gate calibrated on distinct templates, then fresh selective evaluation."""
import sys,json,pathlib,torch,re
from torch import nn
from torch.nn import functional as F
import semantic_v126 as v
from context_gate_v129b import feature,dataset,WORDS,GROUPS,mapping
from frozen_lexical_v116 import digest
from raw_memory_v122b import Encoder
from entity_attention_v125 import Attention,Memory,Response
CALP=['please set {e} as {w}','{e} has become {w} now','kindly change {e} to {w}']
CALN=['{e} wrote the word {w}','spell out {w} for {e}','{e} talked about the word {w}','read the word {w} to {e}']
TESTP=['please record {e} as {w} now','{e} is currently {w}','change {e} to {w} today']
TESTN=['{e} discussed the word {w}','read aloud {w} for {e}','{e} asked about the spelling of {w}']
def samples(pos,neg,words):
 x=torch.cat((dataset(pos,words),dataset(neg,words)));y=torch.cat((torch.ones(len(pos)*len(words)*len(v.NAMES)),torch.zeros(len(neg)*len(words)*len(v.NAMES)))).long();return x,y
def metric(logits,y,t):
 p=(logits/t).softmax(-1)[:,1];return dict(n=len(y),brier=float(((p-y)**2).mean()),nll=float(F.cross_entropy(logits/t,y)),accepted_positive=int(((p>=.8)&(y==1)).sum()),accepted_negative=int(((p>=.8)&(y==0)).sum()),positives=int(y.sum()),negatives=int((y==0).sum()),uncertain=int(((p>.2)&(p<.8)).sum()))
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True);original=v.parse;v.SYN=GROUPS
 for seed in (11501,11502,11503):
  p=next(pathlib.Path(root).rglob(f'v129b-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True);gate=nn.Sequential(nn.Linear(512,32),nn.Tanh(),nn.Linear(32,2));gate.load_state_dict(ck['gate']);gate.eval()
  emb=nn.Embedding(len(WORDS),24);emb.load_state_dict(ck['embedding']);head=nn.Linear(24,ck['context_head']['weight'].shape[0]);head.load_state_dict(ck['context_head']);mp=mapping((emb,head),'distribution')
  enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();att=Attention();att.load_state_dict(ck['attention']);att.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval();dec=Response();dec.load_state_dict(ck['response']);dec.eval()
  with torch.no_grad():
   x,y=samples(CALP,CALN,[w for g in GROUPS for w in g[:2]]);z=gate(x);t=min([1.,1.5,2.,3.,4.],key=lambda a:float(F.cross_entropy(z/a,y)));x,y=samples(TESTP,TESTN,[w for g in GROUPS for w in g[2:]]);z=gate(x)
   def parse(m,q):
    ts=re.findall('[a-z0-9]+',q.lower());n=sum(w in mp for w in ts)
    if n>1 or (n==1 and float((gate(feature(q)[None])/t).softmax(-1)[0,1])<.8):return None
    return original(m,' '.join(mp.get(w,w) for w in ts))
   v.parse=parse;scores=v.evaluate(enc,att,mem,dec,seed+930000)
  assert digest(p)==h
  print(json.dumps(dict(protocol='genesis-v130b-conservative-calibration',seed=seed,temperature=t,raw=metric(z,y,1.),calibrated=metric(z,y,t),dialogue=scores,authority=False,caveat='Frozen gate; distinct synthetic calibration/test templates; temperature restricted to >=1 to avoid sharpening; chosen by calibration NLL, no guarantee under real distribution shift.')),flush=True)
  torch.save(dict(**ck,temperature=t,threshold=.8),dest/f'v130b-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
