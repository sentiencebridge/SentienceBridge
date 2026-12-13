"""V144: independent learned slot-role representation and joint structure diagnostics.
Known closed-domain lexicon; no authorization or external action."""
import sys,json,pathlib,torch,random,re
from torch import nn
from torch.nn import functional as F
from structural_intent_v141 import *
from structural_intent_v142 import TRAIN142,TEST142
from structural_intent_v143 import TRAIN143,TEST143,CAL143,negatives,matrix,prob,report
from support_contrast_v136b import build,other,NEG_PREFIX,NEG_OTHER
TRAIN144=[['file the value {v} for {e} under {a}','store a {a} value of {v} for {e}'],['turn to the topic of {e}','our focus should now be {e}'],['retrieve the stored {a} for {e}','give me the entry filed as {e} {a}'],['retrieve its stored {a}','give me the entry filed as its {a}']]
TEST144=[['the {a} field belonging to {e} should contain {v}','under {a} file {v} on behalf of {e}'],['from this point the topic is {e}','consider the subject of {e} now'],['for {e} what does the {a} field contain','identify the saved entry for {e} under {a}'],['for it what does the {a} field contain','identify the saved entry under its {a}']]
CAL144=[['record {v} in the {a} entry belonging to {e}'],['change the subject over to {e}'],['give the entry for {e} filed under {a}'],['give the entry for it filed under {a}']]
class Prior143(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.h=nn.Sequential(nn.Linear(512,96),nn.ReLU(),nn.Linear(96,4))
 def forward(self,x,s):
  o,a,e,v=self.base(x,s);return o+self.h(s),a,e,v
class Roles144(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.base.requires_grad_(False);self.role=nn.Sequential(nn.Linear(1024,96),nn.ReLU(),nn.Linear(96,16));nn.init.zeros_(self.role[-1].weight);nn.init.zeros_(self.role[-1].bias)
 def forward(self,x,s):
  r=self.role(torch.cat((x,s),-1)).reshape(-1,4,4);return tuple(z+r[:,i] for i,z in enumerate(self.base(x,s)))
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 forms=[a+b+c+d+e+f+g+h+i+j+k+l for a,b,c,d,e,f,g,h,i,j,k,l in zip(TRAIN139,TEST139,TRAIN140,TEST140,TRAIN141,TEST141,TRAIN142,TEST142,TRAIN143,TEST143,TRAIN144,NOVEL138)]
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
 good=list(dict.fromkeys(q for q,_ in rows));bad=negatives(good,NEG_PREFIX+['cancel this instruction: ','leave unchanged: ','do not under any circumstances ','reject this request: ','abstain from attempting to ','please cancel the instruction to '],NEG_OTHER+['set unknown {a} to {v}','erase the record of {e} {a}'])
 goodcal=build(CAL144,True);badcal=negatives(goodcal,['decline to ','do not carry out '],['leave the {a} for {e} untouched','write poetry about {e}'])
 goodtest=build(TEST144,True);badtest=negatives(goodtest,['avoid carrying out ','do not execute this request: '],['cancel the update for {e} {a}','paint a picture of {e}','destroy the {a} field for {e}'])
 assert not set(goodcal)&set(goodtest) and not set(good)&set(goodtest) and not set(badcal)&set(badtest)
 gx,gy,cx,cy,tx,ty=map(matrix,[good,bad,goodcal,badcal,goodtest,badtest])
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+144);p=next(pathlib.Path(root).rglob(f'v143-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  base=Prior143(Structural(IntentOnly140(IntentOnly(ValueOnly(Parse())))));base.load_state_dict(ck['structure143']);base.eval();d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  def score(m):
   m.eval();return {n:evaluate(m,d,mem,att,seed+9440000,128,f,a,v) for n,f,a,v in [('familiar',TEST,False,False),('prior',FRESH,True,True),('prior142',TEST142,True,True),('prior143',TEST143,True,True),('novel',TEST144,True,True)]}
  before=score(base);m=Roles144(base);opt=torch.optim.AdamW(m.role.parameters(),lr=.0007)
  for _ in range(650):
   j=torch.randint(len(x),(256,));z=m(x[j],s[j]);loss=sum(F.cross_entropy(zz,y[j,i],ignore_index=-100) for i,zz in enumerate(z))+.04*m.role(torch.cat((x[j],s[j]),-1)).square().mean();opt.zero_grad();loss.backward();opt.step()
  after=score(m);old=nn.Sequential(nn.Linear(1024,64),nn.ReLU(),nn.Linear(64,2));old.load_state_dict(ck['support_gate143']);old.eval();gate=nn.Sequential(nn.Linear(1024,64),nn.ReLU(),nn.Linear(64,2));gate.load_state_dict(ck['support_gate143']);opt=torch.optim.AdamW(gate.parameters(),lr=.0007)
  for _ in range(400):
   a=torch.randint(len(gx),(128,));b=torch.randint(len(gy),(128,));z=torch.cat((gx[a],gy[b]));target=torch.cat((torch.ones(128,dtype=torch.long),torch.zeros(128,dtype=torch.long)));loss=F.cross_entropy(gate(z),target);opt.zero_grad();loss.backward();opt.step()
  gate.eval();a,b=prob(gate,cx),prob(gate,cy);thresholds=sorted(set([float(v) for v in torch.cat((a,b))]+[1.01]));eligible=[t for t in thresholds if report(a,b,t)['false_accepted']/len(b)<=.05];t=max(eligible,key=lambda t:(report(a,b,t)['accepted'],-t))
  print(json.dumps(dict(protocol='genesis-v144-role-residual',seed=seed,before=before,after=after,gate_before=report(prob(old,tx),prob(old,ty),ck['support_threshold143']),calibration=report(a,b,t),gate_after=report(prob(gate,tx),prob(gate,ty),t),authority=False)),flush=True)
  assert digest(p)==h and all(torch.equal(v,ck['structure143'][k]) for k,v in base.state_dict().items());torch.save(dict(ck,structure144=m.state_dict(),support_gate144=gate.state_dict(),support_threshold144=t),dest/f'v144-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
