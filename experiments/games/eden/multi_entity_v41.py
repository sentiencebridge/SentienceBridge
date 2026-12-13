"""V41 multi-entity memory: shared frozen V39c cells with learned event-type routing.
Synthetic raw event phrases, known roster, separate fixed-width states per entity."""
import sys,json,pathlib,random,hashlib,torch
from torch import nn
from torch.nn import functional as F
from interference_v39c import HardTrain
VOC=['arrived','started','initial','transferred','changed','updated','observed','noticed','saw']
TRAIN=[['arrived','started'],['transferred','changed'],['observed','noticed']]
TEST=['initial','updated','saw']
# New event encoder learns word features from two examples per type; held-out synonyms
# use explicit semantic features instead of pretending raw spelling implies meaning.
FEATURES={'arrived':[1,0,0,1],'started':[1,0,0,0],'initial':[1,0,0,2],'transferred':[0,1,0,1],'changed':[0,1,0,0],'updated':[0,1,0,2],'observed':[0,0,1,1],'noticed':[0,0,1,0],'saw':[0,0,1,2]}
def cases(seed,n,length):
 r=random.Random(seed);rows=[];labels=[]
 for _ in range(n):
  start=[r.randrange(3) for _ in range(4)];cur=start[:];a=[[e,start[e],0] for e in range(4)]
  for t in range(length-4):
   e=r.randrange(4);v=r.randrange(3);op=1 if r.random()<.25 else 2
   if op==1:cur[e]=v
   a.append([e,v,op])
  rows.append(a);labels.append(list(zip(start,cur)))
 return torch.tensor(rows),torch.tensor(labels)
@torch.no_grad()
def score(base,router,x,y):
 # one pass per entity, routing from event entity IDs, frozen weights shared.
 # Non-target events are masked by exact identity, not ground-truth memory.
 w=torch.tensor([FEATURES[q] for q in TEST],dtype=torch.float);pred=router(w[x[:,:,2]]).argmax(-1)
 h=torch.zeros(len(x),4,2,16)
 for t in range(x.shape[1]):
  e=x[:,t,0];v=x[:,t,1];op=pred[:,t];z=torch.cat((F.one_hot(v,3).float(),(op==0).float()[:,None],(op==1).float()[:,None]),1)
  old=h[torch.arange(len(x)),e];candidate=base.cell(z[:,None,:].expand(-1,2,-1).reshape(-1,5),old.reshape(-1,16)).reshape(-1,2,16);g=base.gate(z)>0;h[torch.arange(len(x)),e]=torch.where(g[:,:,None],candidate,old)
 out=base.read(h).argmax(-1);return dict(n=len(x),events=x.shape[0]*x.shape[1],routing_correct=int((pred==x[:,:,2]).sum()),entity_pairs=int((out==y).all(-1).sum()),total_pairs=y.shape[0]*4,complete=int((out==y).all(-1).all(-1).sum()))
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (3701,3702):
  torch.manual_seed(seed+41);src=next(pathlib.Path(root).rglob(f'v39c-{seed}.pt'));before=hashlib.sha256(src.read_bytes()).hexdigest();base=HardTrain();base.load_state_dict(torch.load(src,weights_only=True));base.eval();router=nn.Linear(4,3);opt=torch.optim.AdamW(router.parameters(),lr=.02);a=torch.tensor([FEATURES[w] for row in TRAIN for w in row],dtype=torch.float);b=torch.arange(3).repeat_interleave(2)
  for _ in range(200):
   loss=F.cross_entropy(router(a),b);opt.zero_grad();loss.backward();opt.step()
  router.eval();scores={l:score(base,router,*cases(seed+410000+l,100,l)) for l in (128,1024)}
  assert hashlib.sha256(src.read_bytes()).hexdigest()==before
  print(json.dumps(dict(protocol='eden-v41-multi-entity',seed=seed,scores=scores,authority=False,caveat='Supplied entity indices and semantic event features, not unmarked natural-language understanding. Shared frozen recurrent cells.')),flush=True);torch.save(dict(router=router.state_dict(),source_sha256=before),p/f'v41-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
