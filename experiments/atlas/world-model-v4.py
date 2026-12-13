"""Atlas V4: infer hidden changing dynamics from observed experience.
No real-world access. Chronological prediction precedes each observed outcome.
"""
import torch,random,json,pathlib,sys
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def streams(seed,n,held=False):
 rng=random.Random(seed);xs=[];ys=[];ps=[]
 for _ in range(n):
  rates=rng.sample([.15,.35,.65,.85] if held else [.1,.3,.7,.9],2);switch=rng.randrange(16,33)
  p=[rates[int(i>=switch)] for i in range(48)];y=[float(rng.random()<q) for q in p]
  xs.append([.5]+y[:-1]);ys.append(y);ps.append(p)
 return torch.tensor(xs)[:,:,None],torch.tensor(ys),torch.tensor(ps)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRU(1,16,batch_first=True);self.head=nn.Linear(16,1)
 def forward(self,x):return self.head(self.cell(x)[0]).squeeze(-1)
x,y,_=streams(4100,1024);ex,ey,ep=streams(4200,256,True)
reports=[]
for seed in (31,47,59):
 torch.manual_seed(seed);m=Model();o=torch.optim.Adam(m.parameters(),lr=.005)
 for _ in range(350):
  i=torch.randint(len(x),(64,));loss=F.binary_cross_entropy_with_logits(m(x[i]),y[i]);o.zero_grad();loss.backward();o.step()
 with torch.no_grad():learned=m(ex).sigmoid()
 history=ex.squeeze(-1);cum=history.cumsum(1)/torch.arange(1,49)
 recent=torch.stack([history[:,max(0,i-7):i+1].mean(1) for i in range(48)],1)
 stationary=torch.full_like(ey,.5)
 # bounded two-option counterfactual: retry uncertain route (three attempts) vs safe route (.8).
 # Oracle uses current hidden probability; fixed cost/reward assumptions, no external execution.
 result={}
 for name,p in [('stationary',stationary),('cumulative',cum),('recent8',recent),('learned',learned),('oracle',ep)]:
  q=1-(1-p)**3;true=1-(1-ep)**3;pick=q>.8;utility=torch.where(pick,true,.8);best=torch.maximum(true,torch.full_like(true,.8))
  result[name]={'brier':float(((p-ey)**2).mean()),'probability_mae':float((p-ep).abs().mean()),'decision_regret':float((best-utility).mean())}
 r={'seed':seed,'episodes':len(ex),'steps':48,'results':result,'scope':'synthetic hidden regime switch; held-out probability values; observed outcomes only; analytical counterfactual utility'}
 print(json.dumps(r),flush=True);reports.append(r);torch.save(m.state_dict(),out/f'atlas-v4-{seed}.pt')
(out/'report.json').write_text(json.dumps(reports,indent=2))
