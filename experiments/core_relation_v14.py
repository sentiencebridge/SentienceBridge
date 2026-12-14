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
class VariableRelation(nn.Module):
 def __init__(self):
  super().__init__()
  self.pair=nn.Sequential(nn.Linear(6,24),nn.Tanh(),nn.Linear(24,16))
  self.entity=nn.Sequential(nn.Linear(3,16),nn.Tanh(),nn.Linear(16,16))
  self.head=nn.Sequential(nn.Linear(32,24),nn.Tanh(),nn.Linear(24,3))
 def representation(self,x):
  n=x.size(1)
  pairs=[(self.pair(torch.cat((x[:,a],x[:,b]),1))+self.pair(torch.cat((x[:,b],x[:,a]),1)))/2 for a,b in itertools.combinations(range(n),2)]
  pooled=torch.stack(pairs).mean(0)
  return torch.cat((pooled,self.entity(x).amax(1)),1)
 def forward(self,x):return self.head(self.representation(x))
def cardinality_probe(core,output_path):
 # Train only on 2 and 3 entities; independently evaluate 4 and 5.
 torch.manual_seed(14716)
 def build(n,lengths,rep,seed,balanced=False):
  rng=random.Random(seed);x=[];y=[]
  locations=list(itertools.product(range(3),repeat=n))
  if balanced:
   groups=[[loc for loc in locations if len(set(loc))==k] for k in (1,2,3)]
   locations=[rng.choice(group) for group in groups for _ in range(60)]
  for loc in locations:
   for _ in range(rep):
    row=[]
    for v in loc:
     k=rng.choice(lengths);row.append(features(core,rng.randrange(3),[rng.randrange(3) for _ in range(k-1)]+[v]))
    x.append(torch.stack(row));y.append(len(set(loc))-1)
  return torch.stack(x),torch.tensor(y)
 sets=[build(n,(1,2,3),8,1471600+n) for n in (2,3)]
 m=VariableRelation();opt=torch.optim.Adam(m.parameters(),lr=.01)
 for step in range(240):
  opt.zero_grad()
  loss=sum(F.cross_entropy(m(x),y) for x,y in sets)/2
  loss.backward();opt.step()
 m.eval()
 with torch.no_grad():
  for n in (4,5):
   x,y=build(n,(8,9,10),1,1471690+n);pred=m(x).argmax(1)
   per=[int(((pred==y)&(y==i)).sum()) for i in range(3)]
   counts=[int((y==i).sum()) for i in range(3)]
   print('CORE_V17_CARDINALITY '+json.dumps(dict(entities=n,held=int((pred==y).sum()),held_n=len(y),per=per,counts=counts)),flush=True)
  for n in (6,7):
   x,y=build(n,(12,13,14,15),1,1471800+n,balanced=True);pred=m(x).argmax(1)
   per=[int(((pred==y)&(y==i)).sum()) for i in range(3)]
   perm=torch.tensor(list(reversed(range(n))))
   agree=int((m(x[:,perm]).argmax(1)==pred).sum())
   print('CORE_V18_LARGER_SET '+json.dumps(dict(entities=n,held=int((pred==y).sum()),held_n=len(y),per=per,counts=[int((y==i).sum()) for i in range(3)],reverse_agreement=agree)),flush=True)
 # Freeze the learned relational representations; compare a trained language decoder
 # against a matched-capacity decoder receiving a frozen randomly initialized representation.
 class Decoder(nn.Module):
  def __init__(self):
   super().__init__();self.init=nn.Linear(32,24);self.emb=nn.Embedding(10,12);self.cell=nn.GRU(12,24,batch_first=True);self.out=nn.Linear(24,10)
  def forward(self,r,t):
   h=self.init(r).tanh()[None];z,_=self.cell(self.emb(t),h);return self.out(z)
 # IDs: BOS=0, there=1, are=2, is=3, one=4, two=5, three=6, locations=7, EOS=8, location=9.
 def answers(y):
  return torch.tensor([[1,3 if k==0 else 2,4+int(k),9 if k==0 else 7,8] for k in y])
 @torch.no_grad()
 def generate(dec,r):
  tokens=torch.zeros((len(r),1),dtype=torch.long)
  for _ in range(5):tokens=torch.cat((tokens,dec(r,tokens)[:,-1].argmax(1,keepdim=True)),1)
  return tokens[:,1:]
 torch.manual_seed(1471901);random_encoder=VariableRelation().eval()
 train_x=torch.cat([x for x,y in sets if x.shape[1]==3]);train_y=sets[1][1]
 target=answers(train_y);inp=torch.cat((torch.zeros((len(target),1),dtype=torch.long),target[:,:-1]),1)
 for tag,encoder in [('learned',m),('random',random_encoder)]:
  torch.manual_seed(1471902);dec=Decoder();opt2=torch.optim.Adam(dec.parameters(),lr=.01)
  with torch.no_grad():r=encoder.representation(train_x)
  for _ in range(180):
   opt2.zero_grad();loss=F.cross_entropy(dec(r,inp).reshape(-1,10),target.flatten());loss.backward();opt2.step()
  dec.eval()
  with torch.no_grad():
   for n in (4,6,7):
    x,y=build(n,(12,13,14,15),1,1471900+n,balanced=True);truth=answers(y);pred=generate(dec,encoder.representation(x))
    print('CORE_V19_LANGUAGE '+json.dumps(dict(encoder=tag,entities=n,exact=int((pred==truth).all(1).sum()),n=len(y),semantic=int((pred[:,2]==truth[:,2]).sum()),example_tokens=pred[0].tolist())),flush=True)
 # V20: two different intents for the identical scene, with frozen encoder.
 # The question ID is supplied, not inferred from raw natural language.
 vocab=['<bos>','<eos>','there','is','are','one','two','three','distinct','location','locations','yes','no','they','share','occupy','different']
 ix={w:i for i,w in enumerate(vocab)}
 def target20(y,q):
  out=[]
  for k,j in zip(y.tolist(),q.tolist()):
   if j==0: words=['there','is' if k==0 else 'are',['one','two','three'][k],'distinct','location' if k==0 else 'locations']
   else: words=['yes','they','share','one','location'] if k==0 else ['no','they','occupy','different','locations']
   out.append([ix[w] for w in words]+[1])
  return torch.tensor(out)
 class QuestionDecoder(nn.Module):
  def __init__(self):
   super().__init__();self.q=nn.Embedding(2,8);self.init=nn.Linear(40,24);self.emb=nn.Embedding(len(vocab),12);self.cell=nn.GRU(12,24,batch_first=True);self.out=nn.Linear(24,len(vocab))
  def forward(self,r,q,t):
   h=self.init(torch.cat((r,self.q(q)),1)).tanh()[None];z,_=self.cell(self.emb(t),h);return self.out(z)
 def two_questions(x,y):
  return torch.cat((x,x)),torch.cat((y,y)),torch.cat((torch.zeros(len(y),dtype=torch.long),torch.ones(len(y),dtype=torch.long)))
 @torch.no_grad()
 def gen20(dec,r,q):
  t=torch.zeros((len(r),1),dtype=torch.long)
  for _ in range(6):t=torch.cat((t,dec(r,q,t)[:,-1].argmax(1,keepdim=True)),1)
  return t[:,1:]
 tx,ty,tq=two_questions(*sets[1]);truth=target20(ty,tq);inp=torch.cat((torch.zeros((len(ty),1),dtype=torch.long),truth[:,:-1]),1)
 with torch.no_grad():r=m.representation(tx)
 for tag,blind in [('conditioned',False),('question_blind',True)]:
  torch.manual_seed(1472001);dec=QuestionDecoder();op=torch.optim.Adam(dec.parameters(),lr=.01)
  question=torch.zeros_like(tq) if blind else tq
  for _ in range(220):
   op.zero_grad();loss=F.cross_entropy(dec(r,question,inp).reshape(-1,len(vocab)),truth.flatten());loss.backward();op.step()
  dec.eval()
  with torch.no_grad():
   for n in (4,6,7):
    x,y=build(n,(12,13,14,15),1,1472000+n,balanced=True);x,y,q=two_questions(x,y)
    pred=gen20(dec,m.representation(x),torch.zeros_like(q) if blind else q);exact=(pred==target20(y,q)).all(1)
    print('CORE_V20_QUESTION '+json.dumps(dict(model=tag,entities=n,exact=int(exact.sum()),n=len(y),count_exact=int(exact[q==0].sum()),same_exact=int(exact[q==1].sum()),per_intent=len(y)//2)),flush=True)
 # V21: actual token sequences, no inference-time intent IDs.
 from core_question_v21 import question_probe
 question_probe(m,sets[1],build,target20,vocab,output_path)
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
 cardinality_probe(core,path)
 torch.save(m.state_dict(),path);assert core.pins==[hashlib.sha256(p.read_bytes()).hexdigest() for p in core.paths];return m
