"""V21: isolated singleton rehearsal with frozen joint relational expert."""
import sys,json,subprocess,torch,math,re
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v21.mjs')),sys.argv[1]],text=True,timeout=120))
vocab={w:i+2 for i,w in enumerate(sorted({w for r in data['train'] for w in r['text'].split()}))}
ORD=['first','second','third','fourth','fifth','sixth'];PROP=['color','shape','daylight']
def pack(rows):
 t=torch.tensor([[vocab.get(w,1) for w in r['text'].split()]+[0]*(24-len(r['text'].split())) for r in rows]);x=torch.tensor([r['events'] for r in rows]).long()
 return t,x,*[torch.tensor([r[k] for r in rows]) for k in ('reference','target','property','operation','label')]
class Model(nn.Module):
 def __init__(self,specialized):
  super().__init__();self.specialized=specialized;self.single=nn.Linear(64,6);self.intent=nn.Linear(64,2);self.single_prop=nn.Linear(64,3);self.single_answer=nn.Sequential(nn.Linear(96,64),nn.Tanh(),nn.Linear(64,19));self.emb=nn.Embedding(len(vocab)+2,32,padding_idx=0);self.pos=nn.Embedding(24,32);self.enc=nn.Sequential(nn.Linear(32,64),nn.Tanh());self.context=nn.Conv1d(32,64,9,padding=4);self.role=nn.Linear(64,2);self.ordinal=nn.Linear(64,6);self.head=nn.Linear(64,17);self.keys=nn.Embedding(6,24);self.q=nn.Linear(64,48);self.v=nn.Linear(16,32);self.answer=nn.Sequential(nn.Linear(128,64),nn.Tanh(),nn.Linear(64,19))
 def forward(self,t,x):
  e=self.emb(t);mask=t.ne(0)
  h=self.context(e.transpose(1,2)).transpose(1,2).tanh()
  q=h.masked_fill(~mask[:,:,None],-1e4).max(1).values
  inv=self.enc(e).masked_fill(~mask[:,:,None],-1e4).max(1).values
  token=self.ordinal(self.enc(e)).log_softmax(-1);roles=self.role(h).masked_fill(~mask[:,:,None],-1e4).log_softmax(1)
  ref,tar=(torch.logsumexp(token[:,:,None,:]+roles[:,:,:,None],1)).unbind(1)
  _,_,p,op=self.head(q).split((6,6,3,2),1)
  if self.specialized:
   op=self.intent(inv);g=op.softmax(-1)[:,0:1];single=self.single(inv)
   ref=torch.log((g*single.softmax(-1)+(1-g)*ref.softmax(-1)).clamp_min(1e-8))
   tar=torch.log((g*single.softmax(-1)+(1-g)*tar.softmax(-1)).clamp_min(1e-8))
   p=g*self.single_prop(inv)+(1-g)*p
  v=self.v(torch.cat([F.one_hot(x[:,:,0],2),F.one_hot(x[:,:,1],6),F.one_hot(x[:,:,2],3),F.one_hot(x[:,:,3],5)],-1).float())
  a,b=ref,tar
  c=(a.softmax(1)[:,:,None]*v).sum(1);d=(b.softmax(1)[:,:,None]*v).sum(1)
  answer=self.answer(torch.cat([q,c,d],1))
  if self.specialized:answer=g*self.single_answer(torch.cat([inv,c],1))+(1-g)*answer
  return ref,tar,p,op,answer
def parse(text):
 # Deliberately narrow independent grammar; no target metadata used.
 for p,prop in enumerate(PROP):
  for a,o in enumerate(ORD):
   if text in (f'what was the {prop} at the {o} observation',f'at the {o} observation tell me the {prop}',f'tell me the {prop} at the {o} observation'):return a,a,p,0
   for b,z in enumerate(ORD):
    if a!=b and text in (f'compare the {z} observation relative to the {o} observation for {prop}',f'for {prop} compare the {z} observation relative to the {o} observation'):return a,b,p,1
 return None
def verify_value(x,a,b,p,op):
 u,v=x[a],x[b]
 if u[0]!=v[0] or (p==2)!=(u[0]==1):return None
 if op==0:return int(u[1] if p==0 else 6+u[2] if p==1 else 9+u[3])
 if p<2:return 17 if u[p+1]==v[p+1] else 18
 return 14 if v[3]<u[3] else 16 if v[3]>u[3] else 15
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
for seed in (18101,18102):
 for arm in ('joint_equal_updates','isolated_singleton'):
  torch.manual_seed(seed);m=Model(True);opt=torch.optim.AdamW(m.parameters(),lr=.003);t,x,*ys=pack(data['train']);g=torch.Generator().manual_seed(seed+1)
  for step in range(850):
   ids=torch.randint(len(t),(48,),generator=g);z=m(t[ids],x[ids]);loss=sum(F.cross_entropy(v,y[ids]) for v,y in zip(z,ys));opt.zero_grad();loss.backward();opt.step()
  # Freeze the complete relational network before fitting a separate singleton specialist.
  # No gold intent at inference; both arms use the same learned operation prediction.
  single=None
  if arm=='isolated_singleton':
   single=Model(True);so=torch.optim.AdamW(single.parameters(),lr=.003);si=torch.where(ys[3]==0)[0]
   for step in range(450):
    ids=si[torch.randint(len(si),(48,),generator=g)]
    z=single(t[ids],x[ids]);loss=sum(F.cross_entropy(v,y[ids]) for v,y in zip(z,ys));so.zero_grad();loss.backward();so.step()
  if arm=='joint_equal_updates':
   for step in range(450):
    ids=torch.randint(len(t),(48,),generator=g);z=m(t[ids],x[ids]);loss=sum(F.cross_entropy(v,y[ids]) for v,y in zip(z,ys));opt.zero_grad();loss.backward();opt.step()
  def infer(t,x):
   z=m(t,x)
   if single is None:return z
   # Use the learned intent head from the joint network, not expected task labels.
   mask=z[3].argmax(1)==0;u=single(t,x)
   return tuple(torch.where(mask[:,None],a,b) if i!=3 else b for i,(a,b) in enumerate(zip(u,z)))
  @torch.no_grad()
  def audit(name,threshold):
   rows=data[name];t,x,*ys=pack(rows);z=infer(t,x);pred=torch.stack([v.argmax(1) for v in z],1);truth=torch.stack(ys,1);conf=torch.stack([v.softmax(1).max(1).values for v in z]).min(0).values
   exact=(pred==truth).all(1);roles=(pred[:,:4]==truth[:,:4]).all(1)
   keep=[];bad=[]
   for i,r in enumerate(rows):
    a,b,p,op,y=pred[i].tolist();parsed=parse(r['text']);v=verify_value(x[i].tolist(),a,b,p,op)
    keep.append(bool(conf[i]>=threshold and parsed==(a,b,p,op) and v==y))
   keep=torch.tensor(keep)
   # Same episode, reversed semantic roles; report both directional questions correct.
   pairs=sum(bool(exact[i+1] and exact[i+2]) for i in range(0,len(rows),3))
   invalid=[dict(r,text=r['text']+' not') for r in rows];it,ix,*_=pack(invalid);iz=infer(it,ix);ip=torch.stack([v.argmax(1) for v in iz],1)
   neg=sum(parse(r['text'])==tuple(v[:4]) for r,v in zip(invalid,ip.tolist()))
   errors=int((keep&~exact).sum());clusters=len(rows)//3;errclusters=sum(bool((keep&~exact)[i:i+3].any()) for i in range(0,len(rows),3))
   return dict(n=len(rows),episodes=clusters,intent_correct=int((pred[:,3]==truth[:,3]).sum()),singleton_intent_correct=int((pred[::3,3]==0).sum()),singleton_exact=int(exact[::3].sum()),relation_exact=int(exact.sum()-exact[::3].sum()),role_exact=int(roles.sum()),pair_exact=pairs,accepted=int(keep.sum()),errors=errors,error_clusters=errclusters,invalid_n=len(invalid),invalid_accepted=neg)
  opts=[(v,audit('pilot',v)) for v in (.3,.5,.7,.9)]
  eligible=[(v,r) for v,r in opts if r['accepted']>=90 and not r['errors'] and not r['invalid_accepted']]
  chosen=max(eligible,key=lambda u:u[1]['accepted'])[0] if eligible else None
  c=audit('confirm',chosen) if chosen is not None else None;confirmed=bool(c and c['accepted']>=90 and c['errors']==0 and c['invalid_accepted']==0)
  print(json.dumps(dict(protocol='kronos-v22',seed=seed,arm=arm,threshold=chosen,confirmation=c,confirmed=confirmed,held=audit('held',chosen if chosen is not None else .5),authority=False,ingestion=False,scope='equal total gradient updates: joint 1300 versus 850 joint plus 450 isolated singleton; structured series model reported separately')),flush=True)
  torch.save(dict(state=m.state_dict(),singleton=single.state_dict() if single is not None else None,vocab=vocab,specialized=m.specialized),out/f'relation-{seed}-{arm}.pt')

# Separate learned structured-query sequence head: no replay verifier at prediction.
# Inputs are observed events, requested property and three requested indices.
def series_pack(rows):
 rows=[r for r in rows if 'series' in r]
 x=torch.tensor([[r['events'][i] for i in r['series']['indices']] for r in rows])
 prop=torch.tensor([r['property'] for r in rows])
 y=torch.tensor([r['series']['relations'] for r in rows])
 v=torch.cat([F.one_hot(x[:,:,0],2),F.one_hot(x[:,:,1],6),F.one_hot(x[:,:,2],3),F.one_hot(x[:,:,3],5),F.one_hot(prop,3)[:,None].expand(-1,3,-1)],-1).float()
 return v,y
class Series(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.GRU(19,48,batch_first=True);self.head=nn.Linear(48,5)
 def forward(self,x):return self.head(self.enc(x)[0][:,1:])
for seed in (18101,18102,18103):
 torch.manual_seed(seed+700);model=Series();opt=torch.optim.AdamW(model.parameters(),lr=.003);x,y=series_pack(data['train']);g=torch.Generator().manual_seed(seed+701)
 for _ in range(450):
  ids=torch.randint(len(x),(48,),generator=g);loss=F.cross_entropy(model(x[ids]).reshape(-1,5),y[ids].flatten());opt.zero_grad();loss.backward();opt.step()
 model.eval()
 with torch.no_grad():
  for split in ('confirm','held'):
   a,b=series_pack(data[split]);pred=model(a).argmax(-1);ok=pred==b
   print(json.dumps(dict(protocol='kronos-v22-learned-series',seed=seed,split=split,n=len(b),sequence_exact=int(ok.all(1).sum()),step_exact=int(ok.sum()),steps=b.numel(),scope='structured indices and property supplied as query; two learned adjacent comparisons; no verifier during inference',authority=False,ingestion=False)),flush=True)
 torch.save(dict(state=model.state_dict()),out/f'series-{seed}.pt')
