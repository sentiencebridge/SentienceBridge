import torch,random,json,pathlib,hashlib
from torch import nn
from torch.nn import functional as F
def features(core,initial,updates):
 with torch.no_grad():
  h=torch.zeros(1,2,16)
  for i,v in enumerate([initial]+updates):
   a=torch.tensor([[int(v==0),int(v==1),int(v==2),int(i==0),int(i!=0)]],dtype=torch.float32)
   candidate=core.eden.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
   h=torch.where((core.eden.gate(a)>0)[:,:,None],candidate,h)
  return core.reader(torch.cat((h.flatten(1).expand(2,-1),torch.eye(2)),1))[1].softmax(0)
def relation_model():
 return nn.Sequential(nn.Linear(6,24),nn.Tanh(),nn.Linear(24,2))
def train(core,path):
 torch.manual_seed(13701);rng=random.Random(13701)
 def dataset(lengths,rep):
  xs=[];ys=[]
  for a in range(3):
   for b in range(3):
    for _ in range(rep):
     seq=[]
     for v in (a,b):
      initial=rng.randrange(3);n=rng.choice(lengths);updates=[rng.randrange(3) for _ in range(n-1)]+[v]
      seq.append(features(core,initial,updates))
     xs.append(torch.cat(seq));ys.append(int(a==b))
  return torch.stack(xs),torch.tensor(ys)
 x,y=dataset((1,2,3),24);test,truth=dataset((4,5,6,7),12)
 m=relation_model();opt=torch.optim.Adam(m.parameters(),lr=.01)
 for _ in range(250):
  loss=F.cross_entropy(m(x),y);opt.zero_grad();loss.backward();opt.step()
 m.eval()
 with torch.no_grad():correct=int((m(test).argmax(1)==truth).sum());train_correct=int((m(x).argmax(1)==y).sum())
 print('CORE_V13_RELATION_TRAIN '+json.dumps(dict(train=train_correct,train_n=len(y),held=correct,held_n=len(truth))),flush=True)
 torch.save(m.state_dict(),path)
 assert core.pins==[hashlib.sha256(p.read_bytes()).hexdigest() for p in core.paths]
 return m
