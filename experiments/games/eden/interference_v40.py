"""V40 frozen learned-hard-write evaluation at 1024 events; new distractor distributions."""
import sys,json,pathlib,torch,hashlib,random
from interference_v39c import HardTrain
from selective_memory_v38b import Selective
def cases(seed,n,length,mode):
 r=random.Random(seed);xs=[];ys=[]
 for _ in range(n):
  start=r.randrange(3);cur=start;rows=[[start,1,0]]
  for i in range(1,length):
   val=r.randrange(3) if mode!='biased' else r.choices(range(3),[1,1,18])[0]
   update=r.random()<(.005 if mode=='sparse' else .9 if mode=='dense' else .25)
   if mode=='burst' and i>length//8:update=False
   if update:cur=val
   rows.append([val,0,int(update)])
  xs.append(rows);ys.append([start,cur])
 return torch.tensor(xs),torch.tensor(ys)
def main(root):
 torch.set_num_threads(2)
 for seed in (3701,3702):
  p=next(pathlib.Path(root).rglob(f'v39c-{seed}.pt'));h=hashlib.sha256(p.read_bytes()).hexdigest();m=HardTrain();m.load_state_dict(torch.load(p,weights_only=True));m.eval();scores={}
  with torch.no_grad():
   for j,mode in enumerate(['sparse','dense','burst','biased']):
    x,y=cases(seed+400000+j,150,1024,mode);q=m(x)[:,-1].argmax(-1);scores[mode]=dict(n=len(x),early=int((q[:,0]==y[:,0]).sum()),current=int((q[:,1]==y[:,1]).sum()),both=int((q==y).all(1).sum()))
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h
  print(json.dumps(dict(protocol='eden-v40-frozen-extrapolation',seed=seed,length=1024,scores=scores,authority=False,caveat='Synthetic marked events; no further learning or actual game frames.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
