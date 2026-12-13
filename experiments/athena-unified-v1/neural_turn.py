"""Bounded frozen neural inference for a synthetic structured private conversation.
No network, training, external models, personal data or commercial dependencies."""
import json,sys,pathlib,torch,hashlib
from torch.nn import functional as F
root,groot,eroot=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'genesis-source/genesis'))
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from generative_v147 import LM,words
from interference_v39c import HardTrain
torch.set_num_threads(2)
gp=next(pathlib.Path(groot).rglob('g12-14702.pt'));ep=next(pathlib.Path(eroot).rglob('v39c-3701.pt'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=(sha(gp),sha(ep))
g=torch.load(gp,weights_only=True);lm=LM(len(g['vocab']),g['dim'],g['context']);lm.load_state_dict(g['state']);lm.eval()
mem=HardTrain();mem.load_state_dict(torch.load(ep,weights_only=True));mem.eval()
names=['alder','birch','cedar','willow'];places=['grove','river','tower'];ix={w:i for i,w in enumerate(g['vocab'])}
request=json.load(sys.stdin);events=request['events'];target=request['target'];other=(target+1)%4
assert type(target) is int and 0<=target<4 and 4<=len(events)<=1028
assert all(type(e) is list and len(e)==3 and all(type(v) is int for v in e) and 0<=e[0]<4 and 0<=e[1]<3 and 0<=e[2]<3 for e in events)
assert [e[0] for e in events[:4]]==list(range(4)) and all(e[2]==0 for e in events[:4]) and all(e[2]!=0 for e in events[4:])
h=torch.zeros(4,2,16)
with torch.no_grad():
 for e,v,op in events:
  a=torch.tensor([[float(v==i) for i in range(3)]+[float(op==0),float(op==1)]])
  old=h[e:e+1];candidate=mem.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),old.reshape(-1,16)).reshape(1,2,16);h[e:e+1]=torch.where((mem.gate(a)>0)[:,:,None],candidate,old)
 reads=mem.read(h).argmax(-1)
 old=int(reads[target,0]);latest=int(reads[target,1]);second=int(reads[other,1])
 n,m=names[target],names[other]
 prompt=f'{m} is at the {places[second]}. {n} was at the {places[old]}. update: {n} is at the {places[latest]}. where is {n} now?'
 ids=[2]+[ix.get(w,1) for w in words(prompt)]+[3];out=[]
 for _ in range(24):
  logits=lm(torch.tensor([ids[-64:]]))[0,-1].clone();logits[:4]=-float('inf');k=int(logits.argmax())
  if k==4:break
  out.append(g['vocab'][k]);ids.append(k)
assert pins==(sha(gp),sha(ep))
print(json.dumps({'answer':' '.join(out),'entity':n,'location':places[latest],'checkpoint_sha256':pins,'authority':False}))
