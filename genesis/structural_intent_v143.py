"""V142 structural replay and independent risk-constrained support calibration."""
import sys,json,pathlib,torch
from torch import nn
from torch.nn import functional as F
from structural_intent_v141 import *
from structural_intent_v142 import TRAIN142,TEST142,CAL142
TRAIN143=[["put the recorded {a} of {e} at {v}","register {v} for {e} {a}"],["discuss {e} from here onward","let us consider {e} instead"],["read the saved entry under {a} for {e}","tell me the stored {a} belonging to {e}"],["read the saved entry under its {a}","tell me the stored {a} belonging to it"]]
TEST143=[["the value to record under {a} for {e} is {v}","for {e} register {a} with value {v}"],["we will now consider {e}","take {e} as the next discussion subject"],["for {e} retrieve what was filed under {a}","which recorded value is its {a} for {e}"],["for it retrieve what was filed under {a}","which recorded value is its {a}"]]
CAL143=[["store {v} in the entry for {e} {a}"],["focus our attention upon {e}"],["give the saved {a} entry of {e}"],["give its saved {a} entry"]]
from support_contrast_v136b import build,other,NEG_PREFIX,NEG_OTHER
from semantic_selective_v137 import CAL,CALNEG,TESTNEG
def negatives(good,prefix,extra):return list(dict.fromkeys(other(extra)+[p+q for p in prefix for q in good]))
def matrix(qs):return torch.stack([torch.cat((feature(q),structure(q))) for q in qs])
@torch.no_grad()
def prob(m,x):return m(x).softmax(-1)[:,1]
def report(a,b,t):return dict(valid=len(a),accepted=int((a>=t).sum()),invalid=len(b),false_accepted=int((b>=t).sum()),threshold=t)
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 forms=[a+b+c+d+e+f+g+h+i+j for a,b,c,d,e,f,g,h,i,j in zip(TRAIN139,TEST139,TRAIN140,TEST140,TRAIN141,TEST141,TRAIN142,TEST142,TRAIN143,NOVEL138)]
 rows=[(q,r[0]) for q,r in samples()]
 for op,fs in enumerate(forms):
  rows.extend((q,op) for q in build([fs if j==op else [] for j in range(4)]))
 rows=list(dict.fromkeys(rows));x=torch.stack([feature(q) for q,_ in rows]);s=torch.stack([structure(q) for q,_ in rows]);y=torch.tensor([r for _,r in rows])
 good=list(dict.fromkeys(q for q,_ in rows));bad=negatives(good,NEG_PREFIX+['cancel this: ','please refrain from ','leave unchanged: ','do not under any circumstances ','instead of doing this, ignore: ','reject this: '],NEG_OTHER+['set {e} {a} and then delete it','erase the entire {a} for {e}'])
 goodcal=build(CAL143,True);badcal=negatives(goodcal,['never carry out ','refuse the instruction to '],['leave {e} {a} untouched','calculate the weight of {e}'])
 goodtest=build(TEST143,True);badtest=negatives(goodtest,['abstain from attempting to ','please cancel the instruction to '],['do nothing to the {a} for {e}','invent a biography for {e}','set unknown {a} to {v}'])
 assert not set(goodcal)&set(goodtest) and not set(good)&set(goodtest) and not set(badcal)&set(badtest)
 gx,gy,cx,cy,tx,ty=map(matrix,[good,bad,goodcal,badcal,goodtest,badtest])
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+143);p=next(pathlib.Path(root).rglob(f'v142-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  base=Structural(IntentOnly140(IntentOnly(ValueOnly(Parse()))));base.load_state_dict(ck['structure141']);base.eval();d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  class Residual(nn.Module):
   def __init__(self):
    super().__init__();self.base=base;self.base.requires_grad_(False);self.h=nn.Sequential(nn.Linear(512,96),nn.ReLU(),nn.Linear(96,4));nn.init.zeros_(self.h[-1].weight);nn.init.zeros_(self.h[-1].bias)
   def forward(self,x,s):
    o,a,e,v=self.base(x,s);return o+self.h(s),a,e,v
  def score(m):
   m.eval();return {n:evaluate(m,d,mem,att,seed+9430000,128,f,a,v) for n,f,a,v in [('familiar',TEST,False,False),('prior',FRESH,True,True),('prior141',TEST141,True,True),('prior142',TEST142,True,True),('novel',TEST143,True,True)]}
  before=score(base);m=Residual();opt=torch.optim.AdamW(m.h.parameters(),lr=.0007)
  for _ in range(400):
   j=torch.randint(len(x),(256,));loss=F.cross_entropy(m(x[j],s[j])[0],y[j])+.02*m.h(s[j]).square().mean();opt.zero_grad();loss.backward();opt.step()
  after=score(m);gate=nn.Sequential(nn.Linear(1024,64),nn.ReLU(),nn.Linear(64,2));opt=torch.optim.AdamW(gate.parameters(),lr=.002)
  for _ in range(550):
   a=torch.randint(len(gx),(128,));b=torch.randint(len(gy),(128,));z=torch.cat((gx[a],gy[b]));target=torch.cat((torch.ones(128,dtype=torch.long),torch.zeros(128,dtype=torch.long)));loss=F.cross_entropy(gate(z),target);opt.zero_grad();loss.backward();opt.step()
  gate.eval();a,b=prob(gate,cx),prob(gate,cy);thresholds=sorted(set([float(v) for v in torch.cat((a,b))]+[1.01]));eligible=[t for t in thresholds if report(a,b,t)['false_accepted']/len(b)<=.05];t=max(eligible,key=lambda t:(report(a,b,t)['accepted'],-t))
  old=nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Linear(64,2));old.load_state_dict(ck['support_gate137']);old.eval();prior=report(prob(old,tx[:,:512]),prob(old,ty[:,:512]),ck['support_threshold137'])
  print(json.dumps(dict(protocol='genesis-v143-structure-calibrated',seed=seed,before=before,after=after,gate_before=prior,calibration=report(a,b,t),gate_after=report(prob(gate,tx),prob(gate,ty),t),authority=False)),flush=True)
  assert digest(p)==h and all(torch.equal(v,ck['structure141'][k]) for k,v in base.state_dict().items());torch.save(dict(ck,structure143=m.state_dict(),support_gate143=gate.state_dict(),support_threshold143=t),dest/f'v143-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
