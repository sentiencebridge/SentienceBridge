"""V39c: train hard forward writes with straight-through learned gates.
Compare against frozen V38b on the same fresh shifted 640-event cases."""
import sys,json,pathlib,torch,hashlib
from torch.nn import functional as F
from selective_memory_v38b import Selective,targets
from interference_v39 import cases
class HardTrain(Selective):
 def forward(self,x):
  z=torch.cat((F.one_hot(x[:,:,0],3).float(),x[:,:,1:].float()),-1);h=torch.zeros(len(x),2,16,device=x.device);out=[]
  for t in range(z.shape[1]):
   a=z[:,t];candidate=self.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16);soft=self.gate(a).sigmoid();g=(soft>.5).float()+soft-soft.detach();h=h+(candidate-h)*g[:,:,None];out.append(self.read(h))
  return torch.stack(out,1)
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 for seed in (5703,5704):
  torch.manual_seed(seed+39);parent_seed=seed-1000;p=next(pathlib.Path(root).rglob(f'v38b-{parent_seed}.pt'));h=hashlib.sha256(p.read_bytes()).hexdigest();base=Selective();base.load_state_dict(torch.load(p,weights_only=True));base.eval();m=HardTrain();m.load_state_dict(base.state_dict());opt=torch.optim.AdamW(m.parameters(),lr=.003)
  sets=[cases(seed+392000+j,512,48,mode)[0] for j,mode in enumerate(['sparse','dense','burst','biased'])]
  for step in range(320):
   x=sets[step%4];a=x[torch.randint(len(x),(32,))];z=torch.cat((F.one_hot(a[:,:,0],3).float(),a[:,:,1:].float()),-1);gate=torch.stack((a[:,:,1],(a[:,:,1].bool()|a[:,:,2].bool()).long()),-1).float();loss=F.cross_entropy(m(a).reshape(-1,3),targets(a).reshape(-1))+F.binary_cross_entropy_with_logits(m.gate(z),gate);opt.zero_grad();loss.backward();opt.step()
  m.eval();scores={}
  with torch.no_grad():
   for j,mode in enumerate(['sparse','dense','burst','biased']):
    a,b=cases(seed+393000+j,300,640,mode);q=m(a)[:,-1].argmax(-1);old=base(a)[:,-1].argmax(-1);scores[mode]=dict(n=len(a),early=int((q[:,0]==b[:,0]).sum()),current=int((q[:,1]==b[:,1]).sum()),both=int((q==b).all(1).sum()),baseline_both=int((old==b).all(1).sum()))
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h
  print(json.dumps(dict(protocol='eden-v39c-learned-hard-write',seed=seed,scores=scores,source_unchanged=True,authority=False,caveat='Synthetic marked events; supervised learned gates; 48-event adaptation, 640-event evaluation.')),flush=True);torch.save(m.state_dict(),dest/f'v39c-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
