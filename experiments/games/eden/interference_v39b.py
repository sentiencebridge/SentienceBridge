"""V39: evaluate frozen selective memory under longer distractor bursts, sparse updates and shifted value distributions."""
import sys,json,pathlib,random,hashlib,torch
from selective_memory_v38b import Selective
from torch.nn import functional as F
class Hard(Selective):
 def forward(self,x):
  z=torch.cat((F.one_hot(x[:,:,0],3).float(),x[:,:,1:].float()),-1);h=torch.zeros(len(x),2,16,device=x.device)
  for t in range(z.shape[1]):
   a=z[:,t];candidate=self.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16);g=self.gate(a)>0;h=torch.where(g[:,:,None],candidate,h)
  return self.read(h)[:,None]
def cases(seed,n,length,mode):
 r=random.Random(seed);x=[];y=[]
 for _ in range(n):
  start=r.randrange(3);current=start;rows=[[start,1,0]]
  for t in range(1,length):
   val=r.randrange(3) if mode!='biased' else r.choices(range(3),[8,1,1])[0]
   update=r.random()<(.03 if mode=='sparse' else .55 if mode=='dense' else .25)
   if mode=='burst' and t>length//3:update=False
   if update:current=val
   rows.append([val,0,int(update)])
  x.append(rows);y.append([start,current])
 return torch.tensor(x),torch.tensor(y)
def main(root):
 torch.set_num_threads(2)
 for seed in (3701,3702):
  p=next(pathlib.Path(root).rglob(f'v38b-{seed}.pt'));h=hashlib.sha256(p.read_bytes()).hexdigest();m=Selective();m.load_state_dict(torch.load(p,weights_only=True));m.eval();hard=Hard();hard.load_state_dict(m.state_dict());hard.eval();scores={}
  with torch.no_grad():
   for j,mode in enumerate(['sparse','dense','burst','biased']):
    a,b=cases(seed+391000+j,300,640,mode);q=hard(a)[:,-1].argmax(-1);old=m(a)[:,-1].argmax(-1);scores[mode]=dict(baseline_both=int((old==b).all(1).sum()),n=len(a),early=int((q[:,0]==b[:,0]).sum()),current=int((q[:,1]==b[:,1]).sum()),both=int((q==b).all(1).sum()))
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h
  print(json.dumps(dict(protocol='eden-v39b-hard-gate',seed=seed,scores=scores,sequence_length=640,source_unchanged=True,authority=False,caveat='Marked synthetic events, frozen V38b, no new learning or actual game deployment.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
