"""V38: token-level cross attention and learned copy gate; frozen V37 retriever and matched decoder control.
Synthetic closed-vocabulary research only; no promotion or authority.
"""
import sys,pathlib,torch,random,json,hashlib
from torch.nn import functional as F
from torch import nn
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES,corpus
torch.set_num_threads(2)
root,out,prior=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
locs=('grove','river','tower','forest','orchard','harbor','meadow','canyon')
class EntityMemory(nn.Module):
 def __init__(self,v,dim,initial):
  super().__init__();self.emb=nn.Embedding(v,dim,padding_idx=0);self.emb.weight.data.copy_(initial)
  self.enc=nn.GRU(dim,48,batch_first=True);self.key=nn.Linear(48,48);self.query=nn.Linear(48,48);self.recency=nn.Linear(48,1);self.init=nn.Linear(96,64);self.dec=nn.GRU(dim,64,batch_first=True);self.head=nn.Linear(64,v)
 def encode(self,x):
  h=self.enc(self.emb(x))[0];length=(x!=0).sum(-1).clamp_min(1)-1
  return h[torch.arange(len(x)),length]
 def memory(self,e,q,ablate=False):
  b,n,t=e.shape;v=self.encode(e.reshape(-1,t)).reshape(b,n,-1);qv=self.encode(q)
  scores=(self.key(v)*self.query(qv)[:,None]).sum(-1)/48**.5+self.recency(v).squeeze(-1)*0+torch.arange(n,device=e.device)[None]*.5
  scores=scores.masked_fill((e!=0).sum(-1)==0,-1e4)
  w=scores.softmax(-1)
  if ablate:w=(e!=0).any(-1).float();w=w/w.sum(-1,keepdim=True).clamp_min(1)
  mem=(w[:,:,None]*v).sum(1);return self.init(torch.cat((qv,mem),1)).tanh()[None],scores
 def forward(self,e,q,a,ablate=False):
  h,s=self.memory(e,q,ablate);return self.head(self.dec(self.emb(a),h)[0]),s
class AttentiveMemory(EntityMemory):
 def __init__(self,v,dim,initial,copy):
  super().__init__(v,dim,initial);self.copy=copy;self.tokenkey=nn.Linear(dim,64);self.fuse=nn.Linear(64+dim,64);self.gate=nn.Linear(64+dim,1)
 def prepare(self,e,q,ablate=False):
  h,s=self.memory(e,q,ablate);w=s.softmax(-1)
  if ablate:w=torch.full_like(w,1/w.shape[1])
  flat=e.flatten(1);emb=self.emb(flat);prior=w[:,:,None].expand_as(e).flatten(1).clamp_min(1e-9).log()
  return h,s,flat,emb,prior
 def decode(self,a,h,flat,emb,prior):
  z,h=self.dec(self.emb(a),h)
  att=(z@self.tokenkey(emb).transpose(1,2)/8+prior[:,None]).masked_fill(flat[:,None]==0,-1e4).softmax(-1)
  context=att@emb;both=torch.cat((z,context),-1);logits=self.head(self.fuse(both).tanh())
  if not self.copy:return logits,h
  prob=logits.softmax(-1);cp=torch.zeros_like(prob).scatter_add(2,flat[:,None].expand(-1,z.shape[1],-1),att)
  gate=self.gate(both).sigmoid();return ((1-gate)*prob+gate*cp).clamp_min(1e-9).log(),h
 def forward(self,e,q,a,ablate=False):
  h,s,flat,emb,prior=self.prepare(e,q,ablate);z,_=self.decode(a,h,flat,emb,prior);return z,s
for seed in (11503,11504):
 torch.manual_seed(seed);rng=random.Random(seed)
 path=next(root.rglob(f'vocab-{seed}-control.pt'));pin=hashlib.sha256(path.read_bytes()).hexdigest()
 ck=torch.load(path,weights_only=True);vocab=ck['vocab'];ix={w:i for i,w in enumerate(vocab)}
 base=LM(len(vocab),ck['dim'],ck['context']);base.load_state_dict(ck['state']);base.eval()
 def eligible(row):
  q,a=row;return all(w in ix for w in words(q+' '+a)) and len(words(q+' '+a))+2<=ck['context']
 def response(n,v):return f'{n} is now at the {v}.'
 def pair(n,d,a,b,c,position,form):
  first=f'{n} was at the {c}.';u=f'update: {n} is at the {a}.';v=f'update: {n} is at the {b}.';noise=f'update: {d} is at the {c}.'
  q=f'where is {n} now?' if form==0 else f'tell me where {n} is now.'
  blocks=[first,u,noise,v] if position==0 else [first,u,v,noise]
  return (' '.join(blocks+[q]),response(n,b))
 train_pairs=[];held_pairs=[]
 # Both answers in each contrast share the same split. Swapping update order
 # changes the answer while leaving the token multiset and distractor fixed.
 for i,n in enumerate(NAMES):
  for held in (False,True):
   allowed=[v for j,v in enumerate(locs) if ((i+j)%3==0)==held]
   for ai,a in enumerate(allowed):
    for b in allowed[ai+1:]:
     c=next(v for v in locs if v not in (a,b));d=NAMES[(i+(3 if held else 1))%len(NAMES)]
     for pos in (0,1):
      form=int(held)
      p=(pair(n,d,a,b,c,pos,form),pair(n,d,b,a,c,pos,form))
      if all(eligible(r) for r in p):(held_pairs if held else train_pairs).append(p)
 # Train new contrast pairs with independently varying distractor identities and
 # locations, and query forms. Held target/final-location pairs remain excluded.
 for i,n in enumerate(NAMES):
  allowed=[v for j,v in enumerate(locs) if (i+j)%3!=0]
  for ai,a in enumerate(allowed):
   for b in allowed[ai+1:]:
    d=NAMES[(i+2)%len(NAMES)];c=next(v for v in reversed(locs) if v not in (a,b))
    for pos in (0,1):
     p=(pair(n,d,a,b,c,pos,1),pair(n,d,b,a,c,pos,1))
     if all(eligible(r) for r in p):train_pairs.append(p)
 # New audit split: held pair, different distractor identity and initial place.
 fresh_pairs=[]
 for i,n in enumerate(NAMES):
  allowed=[v for j,v in enumerate(locs) if (i+j)%3==0]
  for ai,a in enumerate(allowed):
   for b in allowed[ai+1:]:
    d=NAMES[(i+4)%len(NAMES)];c=next(v for v in reversed(locs) if v not in (a,b))
    for pos in (0,1):
     p=(pair(n,d,a,b,c,pos,0),pair(n,d,b,a,c,pos,0))
     if all(eligible(r) for r in p):fresh_pairs.append(p)
 audit_pairs=[]
 for i,n in enumerate(NAMES):
  allowed=[v for j,v in enumerate(locs) if (i+j)%3==0]
  for ai,a in enumerate(allowed):
   for b in allowed[ai+1:]:
    d=NAMES[(i+5)%len(NAMES)];c=next(v for v in locs[2:]+locs[:2] if v not in (a,b))
    for pos in (0,1):
     p=(pair(n,d,a,b,c,pos,0),pair(n,d,b,a,c,pos,0))
     if all(eligible(r) for r in p):audit_pairs.append(p)
 # Train same narrative, different entity query: no answer text in prompt.
 def swap_query(row,n,d,c):
  q,a=row
  if q.endswith(f'where is {n} now?'):q=q[:-len(f'where is {n} now?')]+f'where is {d} now?'
  else:q=q[:-len(f'tell me where {n} is now.')]+f'tell me where {d} is now.'
  return q,response(d,c)
 query_train=[];query_audit=[]
 for i,n in enumerate(NAMES):
  for held0 in (False,True):
   allowed=[v for j,v in enumerate(locs) if ((i+j)%3==0)==held0]
   d=NAMES[(i+(6 if held0 else 2))%len(NAMES)]
   if d==n:continue
   for ai,a in enumerate(allowed):
    for b in allowed[ai+1:]:
     c=next((v for j,v in enumerate(locs) if v not in (a,b) and (((NAMES.index(d)+j)%3==0)==held0)),None)
     if c is None:continue
     for pos in (0,1):
      row=pair(n,d,a,b,c,pos,int(not held0))
      p=(row,swap_query(row,n,d,c))
      if all(eligible(r) for r in p):(query_audit if held0 else query_train).append(p)
 assert query_train and query_audit
 assert not {r for p in query_train for r in p}&{r for p in query_audit for r in p}
 train_pairs+=query_train
 assert audit_pairs and not {r for p in audit_pairs for r in p}&{r for p in train_pairs+held_pairs+fresh_pairs for r in p}
 assert fresh_pairs
 assert not {r for p in fresh_pairs for r in p}&{r for p in train_pairs+held_pairs for r in p}
 assert train_pairs and held_pairs
 train=[r for p in train_pairs for r in p];held=[r for p in held_pairs for r in p]
 assert not set(train)&set(held)
 # Preserve V31 single/double updates, old dialogue and independent test rows.
 replay=[];old_held=[]
 for i,n in enumerate(NAMES):
  for j,v in enumerate(locs):
   a,b=[p for p in locs if p!=v][:2]
   rows=[(f'{n} is at the {v}. where is {n} now?',response(n,v)),(f'{n} was at the {a}. update: {n} is at the {b}. update: {n} is at the {v}. where is {n} now?',response(n,v))]
   ((old_held if (i+j)%3==0 else replay)).extend(r for r in rows if eligible(r))
 broad_train,broad_test,novel=corpus()
 broad_train=[r for r in broad_train if eligible(r)]
 broad_train_set=set(broad_train)
 broad_test=[r for r in broad_test+novel if eligible(r) and r not in broad_train_set]
 random.Random(391).shuffle(broad_test);broad_test=broad_test[:64]
 assert replay and old_held and broad_train and broad_test
 assert not set(train+replay+broad_train)&set(held+old_held+broad_test)
 def enc(q,a):
  pre=[2]+[ix[w] for w in words(q)]+[3];ans=[ix[w] for w in words(a)]+[4];return pre,ans
 def batch(rows):
  xs=[];ys=[];encoded=[enc(*r) for r in rows];size=max(len(p)+len(a)-1 for p,a in encoded)
  for p,a in encoded:
   full=p+a;pad=size-len(full)+1
   xs.append(full[:-1]+[0]*pad);ys.append([-100]*(len(p)-1)+a+[-100]*pad)
  return torch.tensor(xs),torch.tensor(ys)
 @torch.no_grad()
 def probe(m,row):
  ids,ans=enc(*row);res=[]
  for _ in range(24):
   z=m(torch.tensor([ids[-ck['context']:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax());res.append(k)
   if k==4:break
   ids.append(k)
  return res==ans
 def evaluate(m):
  m.eval()
  paired=[tuple(probe(m,r) for r in p) for p in held_pairs]
  fresh=[tuple(probe(m,r) for r in p) for p in fresh_pairs]
  audit=[tuple(probe(m,r) for r in p) for p in audit_pairs]
  query=[tuple(probe(m,r) for r in p) for p in query_audit]
  return dict(query_exact=sum(sum(p) for p in query),query_n=2*len(query),query_pair_correct=sum(all(p) for p in query),query_pair_n=len(query),audit_exact=sum(sum(p) for p in audit),audit_n=2*len(audit),audit_pair_correct=sum(all(p) for p in audit),audit_pair_n=len(audit),fresh_exact=sum(sum(p) for p in fresh),fresh_n=2*len(fresh),fresh_pair_correct=sum(all(p) for p in fresh),fresh_pair_n=len(fresh),interleaved_exact=sum(sum(p) for p in paired),interleaved_n=2*len(paired),both_orders_correct=sum(all(p) for p in paired),pair_n=len(paired),v31_style_exact=sum(probe(m,r) for r in old_held),v31_style_n=len(old_held),broad_exact=sum(probe(m,r) for r in broad_test),broad_n=len(broad_test))
 # Clause boundaries use punctuation only; no semantic parser in the model.
 # Grounding labels derived from the generator's answer in training only.
 def pack(rows):
  es=[];qs=[];ys=[];targets=[]
  for q,a in rows:
   clauses=q.split('. ');events=clauses[:-1];question=clauses[-1]
   assert len(events)==4,(q,events)
   def ids(t,size):
    z=[ix[w] for w in words(t)];assert len(z)<=size;return z+[0]*(size-len(z))
   es.append([ids(e,16) for e in events]);qs.append(ids(question,16))
   ans=words(a);ys.append([ix[w] for w in ans]+[4])
   entity,location=ans[0],next(w for w in ans if w in locs)
   targets.append(max(i for i,e in enumerate(events) if entity in words(e) and location in words(e)))
  return tuple(torch.tensor(x) for x in (es,qs,ys,targets))
 prior_path=next(prior.rglob(f'memory-{seed}.pt'));prior_pin=hashlib.sha256(prior_path.read_bytes()).hexdigest()
 saved=torch.load(prior_path,weights_only=True);assert saved['vocab']==vocab
 for arm in ('attention','copy'):
  torch.manual_seed(seed+38001);rng=random.Random(seed+38000)
  m=AttentiveMemory(len(vocab),ck['dim'],base.emb.weight.detach(),arm=='copy')
  missing,unexpected=m.load_state_dict(saved['state'],strict=False);assert not unexpected and all(k.startswith(('tokenkey','fuse','gate')) for k in missing)
  for mod in (m.emb,m.enc,m.key,m.query,m.recency,m.init):mod.requires_grad_(False)
  opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.003)
  for step in range(700):
   rows=[r for _ in range(12) for r in rng.choice(train_pairs)]
   e,q,y,idx=pack(rows);inp=torch.cat((torch.full((len(y),1),3),y[:,:-1]),1)
   z,scores=m(e,q,inp);weight=torch.where(torch.isin(y,torch.tensor([ix[p] for p in locs])),3.,1.)
   loss=(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').reshape_as(y)*weight).sum()/weight.sum()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  @torch.no_grad()
  def audit(pairs,ablate=False):
   rows=[r for p in pairs for r in p];e,q,y,idx=pack(rows);h,scores,flat,emb,pr=m.prepare(e,q,ablate);a=torch.full((len(y),1),3);pred=[]
   for _ in range(y.shape[1]):
    z,h=m.decode(a,h,flat,emb,pr);a=z.argmax(-1);pred.append(a[:,0])
   p=torch.stack(pred,1);exact=(p==y).all(1);retrieval=scores.argmax(1)==idx
   location=torch.isin(y,torch.tensor([ix[v] for v in locs]));loc=((p==y)|~location).all(1)
   return dict(n=len(rows),exact=int(exact.sum()),location_correct=int(loc.sum()),pair_correct=int(exact.reshape(-1,2).all(1).sum()),pair_n=len(pairs),retrieval_correct=int(retrieval.sum()))
  report=dict(protocol='genesis-eden-v38',arm=arm,seed=seed,prior_sha256=prior_pin,steps=700,query=audit(query_audit),fresh=audit(fresh_pairs),interleaved=audit(held_pairs),distractor=audit(audit_pairs),query_memory_ablated=audit(query_audit,True),authority=False,promotion=False,scope='frozen V37 retrieval, matched decoder updates, token cross attention and optional learned copy; closed vocabulary')
  print(json.dumps(report),flush=True);assert prior_pin==hashlib.sha256(prior_path.read_bytes()).hexdigest() and pin==hashlib.sha256(path.read_bytes()).hexdigest()
  torch.save(dict(state=m.state_dict(),vocab=vocab,dim=ck['dim'],architecture=arm),out/f'memory-{seed}-{arm}.pt')
