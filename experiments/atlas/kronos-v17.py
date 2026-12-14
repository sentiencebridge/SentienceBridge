"""V17: permutation-invariant token encoder and independent singleton query verification."""
import sys,json,subprocess,torch,math
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v17.mjs')),sys.argv[1]],text=True,timeout=90))
# All word types in vocabulary observed in train except deliberate held paraphrase words.
vocab={w:i+1 for i,w in enumerate(sorted({w for r in data['train'] for w in r['text'].split()}))}
def pack(rows):
 t=torch.tensor([[vocab.get(w,0) for w in r['text'].split()]+[0]*(16-len(r['text'].split())) for r in rows])
 x=torch.tensor([r['events'] for r in rows]).long();i=torch.tensor([r['index'] for r in rows]);p=torch.tensor([r['property'] for r in rows]);y=torch.tensor([r['label'] for r in rows]);return t,x,i,p,y
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(vocab)+1,24,padding_idx=0);self.q=nn.Sequential(nn.Linear(24,32),nn.Tanh());self.index=nn.Linear(32,6);self.prop=nn.Linear(32,3);self.role=nn.Linear(32,3);self.key=nn.Embedding(6,24);self.query=nn.Linear(32,24);self.value=nn.Linear(2+6+3+5,32);self.head=nn.Linear(64,14)
 def forward(self,t,x,ablate=False):
  h=self.q(self.emb(t));q=h.masked_fill(t[:,:,None]==0,-1e4).max(1).values;s=self.query(q)@self.key.weight.T/24**.5
  v=torch.cat([F.one_hot(x[:,:,0],2),F.one_hot(x[:,:,1],6),F.one_hot(x[:,:,2],3),F.one_hot(x[:,:,3],5)],-1).float()
  w=s.softmax(1);w=torch.full_like(w,1/6) if ablate else w;ctx=(w[:,:,None]*self.value(v)).sum(1);prop_score=self.role(h).masked_fill(t[:,:,None]==0,-1e4).max(1).values;return self.head(torch.cat((q,ctx),1)),s,prop_score
def upper(e,n):
 if not n or e==n:return 1.
 lo,hi=0.,1.
 for _ in range(40):
  m=(lo+hi)/2;tail=sum(math.comb(n,k)*m**k*(1-m)**(n-k) for k in range(e+1))
  if tail>.05:lo=m
  else:hi=m
 return hi
WORDS=['<pad>','<start>','<end>','the','observation','was','color','shape','daylight','gold','blue','green','violet','white','red','circle','square','triangle','0','25','50','75','100'];IX={w:i for i,w in enumerate(WORDS)}
def target(p,a):return [IX['the'],IX[['color','shape','daylight'][p]],IX['was'],IX[WORDS[9+a]],2]
class Decoder(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(WORDS),16);self.init=nn.Linear(17,32);self.rnn=nn.GRU(16,32,batch_first=True);self.head=nn.Linear(32,len(WORDS))
 def state(self,p,a):return self.init(torch.cat([F.one_hot(p,3),F.one_hot(a,14)],1).float()).tanh()[None]
 def forward(self,p,a,t):return self.head(self.rnn(self.emb(t),self.state(p,a))[0])
 @torch.no_grad()
 def generate(self,p,a):
  h=self.state(p,a);t=torch.ones((len(p),1),dtype=torch.long);out=[]
  for _ in range(5):
   z,h=self.rnn(self.emb(t),h);t=self.head(z).argmax(-1);out.append(t[:,0])
  return torch.stack(out,1)
ORD=['first','second','third','fourth','fifth','sixth']
PROP=['color','shape','daylight']
def verify_query(text,idx,prop):
 # Independent deterministic bounded-language checker: no gold query used.
 tokens=text.split()
 if any(w not in vocab for w in tokens):return False
 ords=[ORD.index(w) for w in tokens if w in ORD];props=[PROP.index(w) for w in tokens if w in PROP]
 return ords==[int(idx)] and props==[int(prop)]
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
# Pilot/confirm use the held paraphrase form, so final test is a fresh episode split, not untouched wording.
for seed in (16101,16102):
 torch.manual_seed(seed);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.003)
 decoder=Decoder();do=torch.optim.AdamW(decoder.parameters(),lr=.003)
 t,x,i,p,y=pack(data['train']);g=torch.Generator().manual_seed(seed+1)
 for step in range(1000):
  ids=torch.randint(len(t),(48,),generator=g);z,s,pr=m(t[ids],x[ids]);loss=F.cross_entropy(z,y[ids])+F.cross_entropy(s,i[ids])+F.cross_entropy(pr,p[ids]);opt.zero_grad();loss.backward();opt.step()
  if step<600:
   yy=torch.tensor([target(int(p[j]),int(y[j])) for j in ids]);inp=torch.cat([torch.ones((len(ids),1),dtype=torch.long),yy[:,:-1]],1);dl=F.cross_entropy(decoder(p[ids],y[ids],inp).flatten(0,1),yy.flatten());do.zero_grad();dl.backward();do.step()
 @torch.no_grad()
 def measure(name,threshold=0,ablate=False):
  t,x,i,p,y=pack(data[name]);z,s,pr=m(t,x,ablate);ix=s.argmax(1);pp=pr.argmax(1);a=z.argmax(1);confidence=torch.stack([v.softmax(1).max(1).values for v in (z,s,pr)]).min(0).values
  # Independent checker verifies the proposed memory property only, not correctness of interpretation.
  v=x[torch.arange(len(x)),ix];valid=((v[:,0]==0)&(pp<2))|((v[:,0]==1)&(pp==2));oracle=torch.where(pp==0,v[:,1],torch.where(pp==1,6+v[:,2],9+v[:,3]))
  generated=decoder.generate(pp,a);expected=torch.tensor([target(int(j),int(k)) for j,k in zip(pp,oracle)]);verified=(generated==expected).all(1)
  semantic=torch.tensor([verify_query(row['text'],j,k) for row,j,k in zip(data[name],ix,pp)])
  before=(confidence>=threshold)&valid&(a==oracle)&verified;keep=before&semantic;correct=(a==y)&(ix==i)&(pp==p);n=int(keep.sum());err=int((keep&~correct).sum())
  gold=torch.tensor([target(int(j),int(k)) for j,k in zip(p,y)]);sentence=(generated==gold).all(1)
  # Counterfactual unsupported property: swap the requested domain, with all words familiar.
  badrows=[]
  for row in data[name]:
   old=['color','shape','daylight'][row['property']];new='color' if old=='daylight' else 'daylight';badrows.append(dict(row,text=row['text'].replace(old,new)))
  bt,bx,_,_,_=pack(badrows);bz,bs,bp=m(bt,bx);bi=bs.argmax(1);bpr=bp.argmax(1);ba=bz.argmax(1);bv=bx[torch.arange(len(bx)),bi];bo=torch.where(bpr==0,bv[:,1],torch.where(bpr==1,6+bv[:,2],9+bv[:,3]));bc=torch.stack([u.softmax(1).max(1).values for u in (bz,bs,bp)]).min(0).values;bk=(bc>=threshold)&(((bv[:,0]==0)&(bpr<2))|((bv[:,0]==1)&(bpr==2)))&(ba==bo)&(decoder.generate(bpr,ba)==torch.tensor([target(int(j),int(k)) for j,k in zip(bpr,bo)])).all(1)
  bpre=bk.clone();bk &= torch.tensor([verify_query(row['text'],j,k) for row,j,k in zip(badrows,bi,bpr)])
  ambig=[dict(row,text=row['text']+' '+ORD[(row['index']+1)%6]) for row in data[name]]
  at,ax,_,_,_=pack(ambig);az,ai,ap=m(at,ax);ambig_keep=sum(verify_query(row['text'],j,k) for row,j,k in zip(ambig,ai.argmax(1),ap.argmax(1)))
  return dict(ambiguity_n=len(ambig),ambiguity_passed_guard=ambig_keep,pre_guard_accepted=int(before.sum()),pre_guard_errors=int((before&~correct).sum()),pre_guard_unsupported=int(bpre.sum()),unsupported_n=len(badrows),unsupported_accepted=int(bk.sum()),generated_exact=int(sentence.sum()),n=len(y),answer_correct=int((a==y).sum()),retrieval_correct=int((ix==i).sum()),property_correct=int((pp==p).sum()),joint_correct=int(correct.sum()),accepted=n,errors=err,upper=upper(err,n))
 opts=[(v,measure('pilot',v)) for v in (.4,.5,.6,.7,.8,.9,.95)]
 eligible=[(v,r) for v,r in opts if r['accepted']>=40 and r['errors']==0 and r['unsupported_accepted']==0];chosen=max(eligible,key=lambda x:x[1]['accepted'])[0] if eligible else None
 conf=measure('confirm',chosen) if chosen is not None else None;confirmed=bool(conf and conf['upper']<=.075 and conf['unsupported_accepted']==0)
 report=dict(protocol='kronos-v17',seed=seed,held=measure('held'),memory_ablated=measure('held',ablate=True),threshold=chosen,confirmation=conf,confirmed=confirmed,selective_held=measure('held',chosen) if confirmed else None,authority=False,ingestion=False,scope='same V16 episodes and split, permutation-invariant learned token pooling for singleton references; deterministic independent query guard; ambiguity counterfactual; not general compositional parsing')
 print(json.dumps(report),flush=True);torch.save(dict(state=m.state_dict(),decoder=decoder.state_dict(),vocab=vocab,words=WORDS),out/f'multidomain-{seed}.pt')
