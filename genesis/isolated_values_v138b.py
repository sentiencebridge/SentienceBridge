"""V138b: isolate learned value residual; preserve operation, entity, attribute and gate."""
import sys,json,pathlib,torch
from torch import nn
from torch.nn import functional as F
from factorized_values_v138 import samples,evaluate,NOVEL138
from semantic_selective_v137 import FRESH,VA
from composition_v134 import Parse,Decode,Attention,TEST,feature
from write_isolation_v133 import Memory133
from frozen_lexical_v116 import digest
class ValueOnly(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.base.requires_grad_(False);self.h=nn.Sequential(nn.Linear(512,96),nn.ReLU(),nn.Linear(96,16))
  nn.init.zeros_(self.h[-1].weight);nn.init.zeros_(self.h[-1].bias)
 def forward(self,x):
  o,a,e,v=self.base(x);r=self.h(x).reshape(-1,4,4);return o,a,e,v+(r*a.softmax(-1)[:,:,None]).sum(1)
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 rows=[(feature(q),r) for q,r in samples() if r[0]==0];x=torch.stack([q for q,r in rows]);y=torch.tensor([r[3] for q,r in rows])
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+1382);p=next(pathlib.Path(root).rglob(f'v137-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  base=Parse();base.load_state_dict(ck['composition_parser']);base.eval();d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  def score(m):
   m.eval();return {name:evaluate(m,d,mem,att,seed+9380000,128,f,a,v) for name,f,a,v in [('familiar',TEST,False,False),('prior',FRESH,True,True),('novel',NOVEL138,True,False),('novel_values',NOVEL138,True,True)]}
  before=score(base);m=ValueOnly(base);opt=torch.optim.AdamW(m.h.parameters(),lr=.003)
  for _ in range(650):
   j=torch.randint(len(x),(128,));loss=F.cross_entropy(m(x[j])[3],y[j]);opt.zero_grad();loss.backward();opt.step()
  after=score(m);assert digest(p)==h and all(torch.equal(t,ck['composition_parser'][k]) for k,t in base.state_dict().items())
  for key in before:
   assert before[key]['write_slots'][:3]==after[key]['write_slots'][:3] and before[key]['false_answers']==after[key]['false_answers']
  print(json.dumps(dict(protocol='genesis-v138b-isolated-value-head',seed=seed,before=before,after=after,gate='unchanged_v137',authority=False)),flush=True)
  torch.save(dict(ck,value_only138b=m.state_dict()),dest/f'v138b-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
