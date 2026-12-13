"""V146: frozen V145 roles, diverse negation training, independent calibrated ensemble.
Known closed-domain lexicon; no authorization or external action."""
import sys,json,pathlib,torch,random,re
from torch import nn
from torch.nn import functional as F
from structural_intent_v141 import *
from structural_intent_v142 import TRAIN142,TEST142
from structural_intent_v143 import TRAIN143,TEST143,CAL143,negatives,matrix,prob,report
from support_contrast_v136b import build,other,NEG_PREFIX,NEG_OTHER
from structural_intent_v144 import Roles144,Prior143,TRAIN144 as PRETRAIN144,TEST144 as PRETEST144,CAL144 as PRECAL144
from structural_intent_v145 import Roles145,TRAIN145 as PRETRAIN145,TEST145 as PRETEST145
TRAIN146=[['put {v} in {e} under the heading {a}'],['let {e} be our topic'],['retrieve {e} field {a}'],['retrieve its field {a}']]
TEST146=[['the entry for {e} in the {a} field is to be {v}'],['switch the discussion to the subject {e}'],['retrieve the contents of {e} under the heading {a}'],['retrieve the contents under its heading {a}']]
CAL146=[['put {v} in the {a} field assigned to {e}'],['turn attention towards {e}'],['give the content of {e} field {a}'],['give the content of its field {a}']]
class Roles146(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.base.requires_grad_(False);self.role=nn.Sequential(nn.Linear(1024,96),nn.ReLU(),nn.Linear(96,16));nn.init.zeros_(self.role[-1].weight);nn.init.zeros_(self.role[-1].bias)
 def forward(self,x,s):
  r=self.role(torch.cat((x,s),-1)).reshape(-1,4,4);return tuple(z+r[:,i] for i,z in enumerate(self.base(x,s)))
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 forms=[a+b+c+d+e+f+g+h+i+j+k+l+m+n+o+p for a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p in zip(TRAIN139,TEST139,TRAIN140,TEST140,TRAIN141,TEST141,TRAIN142,TEST142,TRAIN143,TEST143,PRETRAIN144,PRETEST144,PRETRAIN145,PRETEST145,TRAIN146,NOVEL138)]
 rows=list(samples())
 for op,fs in enumerate(forms):
  for f in fs:
   for ei,e in enumerate(NAMES):
    for ai,a in enumerate(ATTR):
     for vi,v in enumerate(VALUES[ai]):
      if op==0 and held(ei,ai,vi):continue
      for al in [a,NEW[ai]]:
       for vv in [v,VA[ai][vi]]:
        rows.append((f.format(e=e,a=al,v=vv),(op,ai if op!=1 else -100,ei if op!=3 else -100,vi if op==0 else -100)))
 rows=list(dict.fromkeys(rows));x=torch.stack([feature(q) for q,_ in rows]);s=torch.stack([structure(q) for q,_ in rows]);y=torch.tensor([r for _,r in rows])
 good=list(dict.fromkeys(q for q,_ in rows));bad=negatives(good,NEG_PREFIX+['cancel this instruction: ','leave unchanged: ','do not under any circumstances ','reject this request: ','abstain from attempting to ','please cancel the instruction to ','under no conditions ','do not perform the following: ','do not execute this request: ','avoid carrying out ','never attempt to ','stop and do not ','refuse to '],NEG_OTHER+['set unknown {a} to {v}','erase the record of {e} {a}'])
 goodcal=build(CAL146,True);badcal=negatives(goodcal,['avoid doing ','refrain from executing ','please never do this: ','do not act on this: '],['leave the {a} for {e} untouched','write poetry about {e}'])
 goodtest=build(TEST146,True);badtest=negatives(goodtest,['abstain from the following: ','please do not carry out: ','never comply with this: '],['cancel the update for {e} {a}','paint a picture of {e}','destroy the {a} field for {e}'])
 assert not set(goodcal)&set(goodtest) and not set(good)&set(goodtest) and not set(badcal)&set(badtest)
 gx,gy,cx,cy,tx,ty=map(matrix,[good,bad,goodcal,badcal,goodtest,badtest])
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+146);p=next(pathlib.Path(root).rglob(f'v145-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  base=Roles145(Roles144(Prior143(Structural(IntentOnly140(IntentOnly(ValueOnly(Parse())))))));base.load_state_dict(ck['structure145']);base.eval();d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  def score(m):
   m.eval();return {n:evaluate(m,d,mem,att,seed+9460000,128,f,a,v) for n,f,a,v in [('familiar',TEST,False,False),('prior',FRESH,True,True),('prior142',TEST142,True,True),('prior143',TEST143,True,True),('prior144',PRETEST144,True,True),('prior145',PRETEST145,True,True),('novel',TEST146,True,True)]}
  before=score(base);m=Roles146(base);opt=torch.optim.AdamW(m.role.parameters(),lr=.0007)
  for _ in range(250):
   j=torch.randint(len(x),(256,));z=m(x[j],s[j]);loss=sum(F.cross_entropy(zz,y[j,i],ignore_index=-100) for i,zz in enumerate(z))+.18*m.role(torch.cat((x[j],s[j]),-1)).square().mean();opt.zero_grad();loss.backward();opt.step()
  after=score(m);old=nn.Sequential(nn.Linear(1024,64),nn.ReLU(),nn.Linear(64,2));old.load_state_dict(ck['support_gate143']);old.eval();gate=nn.Sequential(nn.Linear(1024,64),nn.ReLU(),nn.Linear(64,2));gate.load_state_dict(ck['support_gate145']);opt=torch.optim.AdamW(gate.parameters(),lr=.0007)
  for _ in range(550):
   a=torch.randint(len(gx),(128,));b=torch.randint(len(gy),(128,));z=torch.cat((gx[a],gy[b]));target=torch.cat((torch.ones(128,dtype=torch.long),torch.zeros(128,dtype=torch.long)));loss=F.cross_entropy(gate(z),target);opt.zero_grad();loss.backward();opt.step()
  gate.eval();a,b=prob(gate,cx),prob(gate,cy);oa,ob=prob(old,cx),prob(old,cy);best=None
  for oldcut in [0.,.5,.9,.99,ck['support_threshold143']]:
   aa=torch.where(oa>=oldcut,a,torch.full_like(a,-1));bb=torch.where(ob>=oldcut,b,torch.full_like(b,-1))
   for t in sorted(set([float(v) for v in torch.cat((aa,bb)) if v>=0]+[1.01])):
    r=report(aa,bb,t)
    if r['false_accepted']==0 and (best is None or (r['accepted'],-r['false_accepted'])>best[0]):best=((r['accepted'],-r['false_accepted']),oldcut,t,r)
  _,oldcut,t,cal=best;ta,tb=prob(gate,tx),prob(gate,ty);ta=torch.where(prob(old,tx)>=oldcut,ta,torch.full_like(ta,-1));tb=torch.where(prob(old,ty)>=oldcut,tb,torch.full_like(tb,-1))
  print(json.dumps(dict(protocol='genesis-v146-diverse-negation',seed=seed,before=before,after=after,gate_before=report(prob(old,tx),prob(old,ty),ck['support_threshold143']),calibration=cal,gate_after=report(ta,tb,t),old_gate_cut=oldcut,authority=False)),flush=True)
  assert digest(p)==h and all(torch.equal(v,ck['structure145'][k]) for k,v in base.state_dict().items());torch.save(dict(ck,structure146=m.state_dict(),support_gate146=gate.state_dict(),support_threshold146=t,old_gate_cut146=oldcut),dest/f'v146-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
