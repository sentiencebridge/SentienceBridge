import torch,random,json,itertools,hashlib
from torch import nn
from torch.nn import functional as F
from core_relation_v13 import features
class Triple(nn.Module):
 def __init__(self):
  super().__init__();self.pair=nn.Sequential(nn.Linear(6,24),nn.Tanh(),nn.Linear(24,16));self.head=nn.Sequential(nn.Linear(16,16),nn.Tanh(),nn.Linear(16,3))
 def forward(self,x):
  pairs=[(self.pair(torch.cat((x[:,a],x[:,b]),1))+self.pair(torch.cat((x[:,b],x[:,a]),1)))/2 for a,b in ((0,1),(0,2),(1,2))]
  return self.head(torch.stack(pairs).sum(0))
def train_triple(core,path):
 torch.manual_seed(14714);rng=random.Random(14714)
 def data(lengths,rep):
  x=[];y=[]
  for loc in itertools.product(range(3),repeat=3):
   for _ in range(rep):
    row=[]
    for v in loc:
     n=rng.choice(lengths);row.append(features(core,rng.randrange(3),[rng.randrange(3) for _ in range(n-1)]+[v]))
    x.append(torch.stack(row));y.append(len(set(loc))-1)
  return torch.stack(x),torch.tensor(y)
 x,y=data((1,2,3),12);test,truth=data((4,5,6,7),6)
 m=Triple();opt=torch.optim.Adam(m.parameters(),lr=.01)
 for _ in range(350):
  loss=F.cross_entropy(m(x),y);opt.zero_grad();loss.backward();opt.step()
 m.eval()
 with torch.no_grad():
  pred=m(test).argmax(1);per=[int(((pred==truth)&(truth==i)).sum()) for i in range(3)]
  print('CORE_V14_TRIPLE_TRAIN '+json.dumps(dict(train=int((m(x).argmax(1)==y).sum()),train_n=len(y),held=int((pred==truth).sum()),held_n=len(truth),per=per,counts=[int((truth==i).sum()) for i in range(3)])),flush=True)
  # Independent evaluation seed and longer histories, with all entity permutations.
  rng=random.Random(1471501)
  fresh,labels=data((8,9,10,11),6)
  correct=int((m(fresh).argmax(1)==labels).sum())
  ref=m(fresh)
  permutations=list(itertools.permutations(range(3)))
  max_delta=max(float((m(fresh[:,list(order)])-ref).abs().max()) for order in permutations)
  invariant=sum(int((m(fresh[:,list(order)]).argmax(1)==ref.argmax(1)).sum()) for order in permutations)
  print('CORE_V15_INDEPENDENT '+json.dumps(dict(held=correct,held_n=len(labels),permutation_agreement=invariant,permutation_n=len(labels)*len(permutations),max_logit_delta=max_delta)),flush=True)
  assert max_delta<1e-4
 torch.save(m.state_dict(),path);assert core.pins==[hashlib.sha256(p.read_bytes()).hexdigest() for p in core.paths];return m
