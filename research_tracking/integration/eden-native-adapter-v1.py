"""Frozen Eden V130 recurrent value encoder and V133 decoder on host observations.
Explicit ordered slots, base-three digit transport; not learned key discovery.
No held target labels, personal data, writes or authority."""
import torch, pathlib, hashlib
from torch import nn
from torch.nn import functional as F
class EdenTransport(nn.Module):
 def __init__(self,base_dir,cell_dir,reader_dir,seed=11503):
  super().__init__()
  self.cell=nn.GRUCell(5,16);self.gate=nn.Linear(5,2);self.read=nn.Linear(16,3)
  paths=[next(pathlib.Path(base_dir).rglob('v39c-3701.pt')),next(pathlib.Path(cell_dir).rglob(f'eden-v130-{seed}-shared_cell-3.pt')),next(pathlib.Path(reader_dir).rglob(f'eden-v133-reader-{seed}.pt'))]
  self.pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
  for p,module,prefix in zip(paths,(self.gate,self.cell,self.read),('gate.','cell.','read.')):
   ck=torch.load(p,weights_only=True);module.load_state_dict({k[len(prefix):]:v for k,v in ck.items() if k.startswith(prefix)})
  self.requires_grad_(False);self.eval()
 @torch.no_grad()
 def transport(self,values,noise=0.,seed=0):
  # Input matrix [episode, observed scalar]; each scalar must be in 0..8.
  assert values.ndim==2 and int(values.min())>=0 and int(values.max())<9
  digits=torch.stack((values//3,values%3),-1).reshape(len(values),-1).long()
  h=torch.zeros(len(values),2,16);bank=[]
  for t in range(digits.shape[1]):
   a=torch.cat((F.one_hot(digits[:,t],3).float(),torch.full((len(values),1),float(t==0)),torch.full((len(values),1),float(t!=0))),1)
   cand=self.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
   h=torch.where((self.gate(a)>0)[:,:,None],cand,h);bank.append(h[:,1].clone())
  latent=torch.stack(bank,1)
  if noise:latent=latent+torch.randn(latent.shape,generator=torch.Generator().manual_seed(seed))*noise
  p=self.read(latent).softmax(-1).reshape(len(values),values.shape[1],2,3)
  decoded=p[:,:,0].argmax(-1)*3+p[:,:,1].argmax(-1)
  return decoded,p
 def verify(self):
  assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for p,h in self.pins.items())
