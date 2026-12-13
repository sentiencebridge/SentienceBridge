"""V37 learned fixed-width episodic compression on synthetic custody event streams.
Preserves V36 game replay benchmarks; no game deployment or external actions."""
import json,sys,pathlib,random,torch
from torch import nn
from torch.nn import functional as F
def data(seed,n,length):
 r=random.Random(seed);x=[];y=[]
 for _ in range(n):
  start=r.randrange(3);current=start;rows=[[start,1,0]]
  for t in range(length-1):
   event=r.randrange(4);val=r.randrange(3)
   if event==0:current=val
   rows.append([val,0,int(event==0)])
  x.append(rows);y.append([start,current])
 return torch.tensor(x),torch.tensor(y)
class Memory(nn.Module):
 def __init__(self):super().__init__();self.gru=nn.GRU(5,32,batch_first=True);self.read=nn.Linear(32,6)
 def forward(self,x):
  z=torch.cat((F.one_hot(x[:,:,0],3).float(),x[:,:,1:].float()),-1);_,h=self.gru(z);return self.read(h[0]).reshape(-1,2,3)
def main(out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (3701,3702):
  torch.manual_seed(seed);m=Memory();opt=torch.optim.AdamW(m.parameters(),lr=.008);x,y=data(seed,2048,20)
  for _ in range(300):
   i=torch.randint(len(x),(64,));loss=F.cross_entropy(m(x[i]).flatten(0,1),y[i].flatten());opt.zero_grad();loss.backward();opt.step()
  m.eval();scores={}
  with torch.no_grad():
   for l in (20,40,80):
    a,b=data(seed+100000+l,400,l);q=m(a).argmax(-1);scores[l]={'n':len(a),'early':int((q[:,0]==b[:,0]).sum()),'current':int((q[:,1]==b[:,1]).sum()),'both':int((q==b).all(1).sum())}
  print(json.dumps(dict(protocol='eden-v37-learned-compression',seed=seed,scores=scores,memory_width=32,authority=False,caveat='Synthetic event streams; not admitted real game frames.')),flush=True);torch.save(m.state_dict(),p/f'v37-{seed}.pt')
if __name__=='__main__':main(sys.argv[1])
