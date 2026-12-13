"""V39: evaluate frozen selective memory under longer distractor bursts, sparse updates and shifted value distributions."""
import sys,json,pathlib,random,hashlib,torch
from selective_memory_v38b import Selective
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
  p=next(pathlib.Path(root).rglob(f'v38b-{seed}.pt'));h=hashlib.sha256(p.read_bytes()).hexdigest();m=Selective();m.load_state_dict(torch.load(p,weights_only=True));m.eval();scores={}
  with torch.no_grad():
   for j,mode in enumerate(['sparse','dense','burst','biased']):
    a,b=cases(seed+390000+j,300,320,mode);q=m(a)[:,-1].argmax(-1);scores[mode]=dict(n=len(a),early=int((q[:,0]==b[:,0]).sum()),current=int((q[:,1]==b[:,1]).sum()),both=int((q==b).all(1).sum()))
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h
  print(json.dumps(dict(protocol='eden-v39-interference',seed=seed,scores=scores,sequence_length=320,source_unchanged=True,authority=False,caveat='Marked synthetic events, frozen V38b, no new learning or actual game deployment.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
