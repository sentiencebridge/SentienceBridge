"""CPU neural mixture-of-experts selector, disjoint synthetic histories."""
import torch,json,sys
from pathlib import Path
from torch import nn
torch.set_num_threads(2)
def data(seed,n,mode):
 g=torch.Generator().manual_seed(seed);p=.1+.8*torch.rand(n,generator=g);q=.1+.8*torch.rand(n,generator=g)
 t=torch.arange(40).float();change=torch.randint(10,30,(n,1),generator=g)
 if mode=='stable':f=torch.zeros(n,40)
 elif mode=='abrupt':f=(t>=change).float()
 else:f=((t-change)/12).clamp(0,1)
 probs=p[:,None]*(1-f)+q[:,None]*f
 obs=(torch.rand(n,40,generator=g)<probs).float()
 # Same observations for all experts. Model sees history only, never latent probabilities or group labels.
 weights=torch.stack([rate**(39-t) for rate in (1.,.97,.94,.85)])
 pred=(1+obs@weights.T)/(2+weights.sum(1))
 x=torch.cat((obs.reshape(n,8,5).mean(2),pred),1)
 future=probs[:,-1]
 labels=(torch.rand(n,32,generator=g)<future[:,None]).float()
 return x,pred,labels
groups=('stable','abrupt','gradual')
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
for seed in (71001,71002,71003):
 train=[data(seed+100*i,2048,m) for i,m in enumerate(groups)]
 x,e,y=map(torch.cat,zip(*train));torch.manual_seed(seed)
 net=nn.Sequential(nn.Linear(12,24),nn.Tanh(),nn.Linear(24,4))
 opt=torch.optim.AdamW(net.parameters(),lr=.003)
 g=torch.Generator().manual_seed(seed+1)
 for step in range(300):
  idx=torch.randint(len(x),(64,),generator=g);p=(net(x[idx]).softmax(-1)*e[idx]).sum(-1)
  loss=(p[:,None]-y[idx]).square().mean();opt.zero_grad();loss.backward();opt.step()
 with torch.no_grad():
  for i,m in enumerate(groups):
   a,b,c=data(seed+20000+100*i,1024,m)
   mix=(net(a).softmax(-1)*b).sum(-1)
   # Pool toward full history if early and recent means agree.
   drift=(a[:,:4].mean(1)-a[:,4:8].mean(1)).abs()
   w=torch.sigmoid((drift-.28)*18)
   modes={'drift_pool':w*mix+(1-w)*b[:,0],**{f'discount_{v}':b[:,j] for j,v in enumerate((1.,.97,.94,.85))},'equal':b.mean(1),'learned_selector':mix}
   print(json.dumps(dict(protocol='exchange-v8',seed=seed,group=m,n=len(a),brier={k:float((v[:,None]-c).square().mean()) for k,v in modes.items()},updates=300,authority=False,scope='supervised neural gating of four fixed estimators on identical histories; no active acquisition, independent synthetic held seeds')),flush=True)
 torch.save(net.state_dict(),out/f'gate-{seed}.pt')