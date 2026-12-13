"""V38 learned selective retention using two gated recurrent slots and intermediate supervision."""
import sys,json,pathlib,torch
from torch import nn
from torch.nn import functional as F
from episodic_compression_v37 import data,Memory as Baseline
class Selective(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRUCell(5,16);self.gate=nn.Linear(5,2);self.read=nn.Linear(16,3)
 def forward(self,x):
  z=torch.cat((F.one_hot(x[:,:,0],3).float(),x[:,:,1:].float()),-1);h=torch.zeros(len(x),2,16,device=x.device);out=[]
  for t in range(z.shape[1]):
   a=z[:,t];candidate=self.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16);g=self.gate(a).sigmoid()[:,:,None];h=h+(candidate-h)*g;out.append(self.read(h))
  return torch.stack(out,1)
def targets(x):
 start=x[:,0,0];current=start;ys=[]
 for t in range(x.shape[1]):
  current=torch.where(x[:,t,2].bool(),x[:,t,0],current);ys.append(torch.stack((start,current),1))
 return torch.stack(ys,1)
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (3701,3702):
  torch.manual_seed(seed+38);src=next(pathlib.Path(root).rglob(f'v37-{seed}.pt'));import hashlib;before=hashlib.sha256(src.read_bytes()).hexdigest();base=Baseline();base.load_state_dict(torch.load(src,weights_only=True));base.eval()
  m=Selective();opt=torch.optim.AdamW(m.parameters(),lr=.008);x,y=data(seed,2048,20)
  for _ in range(400):
   i=torch.randint(len(x),(48,));a=x[i];loss=F.cross_entropy(m(a).reshape(-1,3),targets(a).reshape(-1));opt.zero_grad();loss.backward();opt.step()
  m.eval();scores={}
  with torch.no_grad():
   for l in (20,40,80,120):
    a,b=data(seed+100000+l,400,l);q=m(a)[:,-1].argmax(-1);old=base(a).argmax(-1);scores[l]={'n':len(a),'early':int((q[:,0]==b[:,0]).sum()),'current':int((q[:,1]==b[:,1]).sum()),'both':int((q==b).all(1).sum()),'baseline_early':int((old[:,0]==b[:,0]).sum()),'baseline_current':int((old[:,1]==b[:,1]).sum())}
  assert hashlib.sha256(src.read_bytes()).hexdigest()==before
  print(json.dumps(dict(protocol='eden-v38-selective-memory',seed=seed,scores=scores,width=32,source_unchanged=True,authority=False,caveat='Synthetic marked event types and supervised intermediate targets; no real-world recall guarantee.')),flush=True);torch.save(m.state_dict(),p/f'v38-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
