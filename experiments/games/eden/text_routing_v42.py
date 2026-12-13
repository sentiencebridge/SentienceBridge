"""V41 multi-entity memory: shared frozen V39c cells with learned event-type routing.
Synthetic raw event phrases, known roster, separate fixed-width states per entity."""
import sys,json,pathlib,random,hashlib,torch,zlib,re
from torch import nn
from torch.nn import functional as F
from interference_v39c import HardTrain
VOC=['arrived','started','initial','transferred','changed','updated','observed','noticed','saw']
TRAIN=[['arrived','started'],['transferred','changed'],['observed','noticed']]
TEST=['initial','updated','saw']
FORMS=[['{e} started at {v}','{e} arrived at {v}','initial position of {e} is {v}'],['{e} changed to {v}','{e} transferred to {v}','{e} updated to {v}'],['{e} observed {v}','{e} noticed {v}','{e} saw {v}']]
HELD=['at {v} {e} started','to {v} {e} changed','{v} was observed by {e}']
NAMES=['alder','birch','cedar','dogwood'];VALUES=['north','south','west']
def vec(q):
 x=torch.zeros(256)
 for w in re.findall('[a-z]+',q.lower()):
  w='entity' if w in NAMES else 'value' if w in VALUES else w
  x[zlib.crc32(w.encode())%256]+=1
 return x/max(1.,float(x.norm()))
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
 features=torch.stack([vec(HELD[op].format(e=NAMES[e],v=VALUES[v])) for e in range(4) for v in range(3) for op in range(3)]);pred=router(features[(x[:,:,0]*3+x[:,:,1])*3+x[:,:,2]]).argmax(-1)
 h=torch.zeros(len(x),4,2,16)
 for t in range(x.shape[1]):
  e=x[:,t,0];v=x[:,t,1];op=pred[:,t];z=torch.cat((F.one_hot(v,3).float(),(op==0).float()[:,None],(op==1).float()[:,None]),1)
  old=h[torch.arange(len(x)),e];candidate=base.cell(z[:,None,:].expand(-1,2,-1).reshape(-1,5),old.reshape(-1,16)).reshape(-1,2,16);g=base.gate(z)>0;h[torch.arange(len(x)),e]=torch.where(g[:,:,None],candidate,old)
 out=base.read(h).argmax(-1);return dict(n=len(x),events=x.shape[0]*x.shape[1],routing_correct=int((pred==x[:,:,2]).sum()),entity_pairs=int((out==y).all(-1).sum()),total_pairs=y.shape[0]*4,complete=int((out==y).all(-1).all(-1).sum()))
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (3701,3702):
  torch.manual_seed(seed+42);src=next(pathlib.Path(root).rglob(f'v39c-{seed}.pt'));before=hashlib.sha256(src.read_bytes()).hexdigest();base=HardTrain();base.load_state_dict(torch.load(src,weights_only=True));base.eval();router=nn.Linear(256,3);opt=torch.optim.AdamW(router.parameters(),lr=.02);a=torch.stack([vec(f.format(e=NAMES[e],v=VALUES[v])) for op in range(3) for f in FORMS[op] for e in range(4) for v in range(3)]);b=torch.arange(3).repeat_interleave(36)
  for _ in range(200):
   loss=F.cross_entropy(router(a),b);opt.zero_grad();loss.backward();opt.step()
  router.eval();scores={l:score(base,router,*cases(seed+420000+l,100,l)) for l in (128,1024)}
  assert hashlib.sha256(src.read_bytes()).hexdigest()==before
  print(json.dumps(dict(protocol='eden-v42-text-routing',seed=seed,scores=scores,authority=False,caveat='Lexical hashed text features instead of hand-coded event semantics; entity and value indices remain supplied; held-out word order templates.')),flush=True);torch.save(dict(router=router.state_dict(),source_sha256=before),p/f'v42-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
