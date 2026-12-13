"""V139: train an isolated intent residual, preserve the learned value representation."""
import sys,json,pathlib,torch
from torch import nn
from torch.nn import functional as F
from factorized_values_v138 import samples,evaluate,NOVEL138
from isolated_values_v138b import ValueOnly
from semantic_selective_v137 import FRESH
from composition_v134 import Parse,Decode,Attention,TEST,feature,TRAIN,NAMES,ATTR,VALUES
from write_isolation_v133 import Memory133
from frozen_lexical_v116 import digest
from composition_learning_v136 import NEW
from semantic_selective_v137 import VA
from isolated_intent_v139 import IntentOnly,TEST139 as PREVIOUS139
TRAIN140=[['set down {v} as {e} {a}','write the {a} of {e} as {v}'],['let the conversation be about {e}','focus the conversation on {e}'],['read out {e} recorded {a}','what is recorded for {e} {a}'],['read out its recorded {a}','what is recorded for its {a}']]
TEST140=[['log {v} under {a} for {e}','change the recorded {a} of {e} into {v}'],['let us talk about {e} now','make {e} the focus of this discussion'],['retrieve the {a} entry associated with {e}','what is listed as {e} {a}'],['retrieve the {a} entry associated with it','what is listed as its {a}']]
class IntentOnly140(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.base.requires_grad_(False);self.h=nn.Sequential(nn.Linear(512,96),nn.ReLU(),nn.Linear(96,4));nn.init.zeros_(self.h[-1].weight);nn.init.zeros_(self.h[-1].bias)
 def forward(self,x):
  o,a,e,v=self.base(x);return o+self.h(x),a,e,v
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 rows=[(q,r[0]) for q,r in samples()]
 for op,forms in enumerate([a+b for a,b in zip(TRAIN140,PREVIOUS139)]):
  for f in forms:
   for e in NAMES:
    for a in range(4):
     for v in range(4):
      for al in [ATTR[a],NEW[a]]:
       for vv in [VALUES[a][v],VA[a][v]]:rows.append((f.format(e=e,a=al,v=vv),op))
 rows=list(dict.fromkeys(rows));x=torch.stack([feature(q) for q,_ in rows]);y=torch.tensor([r for _,r in rows])
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+140);p=next(pathlib.Path(root).rglob(f'v139-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  base=IntentOnly(ValueOnly(Parse()));base.load_state_dict(ck['intent_only139']);base.eval();d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  def score(m):
   m.eval();return {name:evaluate(m,d,mem,att,seed+9400000,128,f,a,v) for name,f,a,v in [('familiar',TEST,False,False),('prior',FRESH,True,True),('previous_novel',NOVEL138,True,True),('prior_v139',PREVIOUS139,True,True),('novel',TEST140,True,True)]}
  before=score(base);m=IntentOnly140(base);opt=torch.optim.AdamW(m.h.parameters(),lr=.0007)
  for _ in range(650):
   j=torch.randint(len(x),(256,));logits=m(x[j])[0];loss=F.cross_entropy(logits,y[j])+.015*(m.h(x[j])**2).mean();opt.zero_grad();loss.backward();opt.step()
  after=score(m);assert digest(p)==h and all(torch.equal(t,ck['intent_only139'][k]) for k,t in base.state_dict().items())
  print(json.dumps(dict(protocol='genesis-v140-rehearsal-intent',seed=seed,before=before,after=after,gate='unchanged_v137',authority=False)),flush=True);torch.save(dict(ck,intent_only140=m.state_dict()),dest/f'v140-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
