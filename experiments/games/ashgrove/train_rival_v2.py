"""Bounded combat policy: learn an expert's simulated choices, not real-world actions.
CPU only, held-out scenarios, three seeds; independent of Genesis language weights.
"""
import json,sys,pathlib,torch
from torch import nn
from torch.nn import functional as F
# feature order: normalized distance, rival HP, player HP, player style, cooldown, player dodging
def data(seed,n):
 g=torch.Generator().manual_seed(seed);x=torch.rand((n,6),generator=g);x[:,3]=torch.randint(0,3,(n,),generator=g)/2;x[:,4:]=torch.randint(0,2,(n,2),generator=g).float()
 # A deliberately simple instructor; no cheating from future observations.
 # 0 approach, 1 strike, 2 withdraw, 3 wait/guard.
 y=torch.where(x[:,0]>.28,0,1)
 y=torch.where((x[:,1]<.27)&(x[:,0]<.55),2,y)
 y=torch.where((x[:,4]>.5)|(x[:,5]>.5),3,y)
 return x,y
def train(seed):
 torch.manual_seed(seed);m=nn.Sequential(nn.Linear(6,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,4));x,y=data(seed,8000);opt=torch.optim.AdamW(m.parameters(),lr=.009);g=torch.Generator().manual_seed(seed+20)
 for _ in range(240):
  i=torch.randint(len(x),(256,),generator=g);loss=F.cross_entropy(m(x[i]),y[i]);opt.zero_grad();loss.backward();opt.step()
 return m.eval()
def main(path):
 torch.set_num_threads(2);p=pathlib.Path(path);p.mkdir(parents=True,exist_ok=True);all_ok=True
 for seed in (10701,10702,10703):
  m=train(seed);x,y=data(seed+10000,2500)
  with torch.no_grad():out=m(x).argmax(-1);acc=float(out.eq(y).float().mean());classes=[int(out.eq(i).sum()) for i in range(4)]
  print(json.dumps(dict(protocol='ashgrove-neural-policy-v2',seed=seed,correct=int(out.eq(y).sum()),total=len(y),accuracy=acc,classes=classes,caveat='Imitation of a synthetic instructor; no claim of learned optimal strategy or player enjoyment.')),flush=True)
  all_ok=all_ok and acc>=.93 and min(classes)>0
  if seed==10701:
   torch.onnx.export(m,torch.zeros(1,6),str(p/'rival.onnx'),input_names=['observation'],output_names=['logits'],opset_version=17,dynamo=False)
   (p/'rival-fixture.json').write_text(json.dumps([dict(x=v.tolist(),expected=int(k)) for v,k in zip(x[:100],out[:100])]))
 assert all_ok
if __name__=='__main__':main(sys.argv[1])
