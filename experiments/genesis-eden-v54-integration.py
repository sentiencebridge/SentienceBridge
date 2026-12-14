"""V49: matched-update contextual relevance with within-prompt contrastive loss."""
import sys,pathlib,torch,random,json,hashlib
from torch.nn import functional as F
from torch import nn
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES,corpus
torch.set_num_threads(2)
root,out,prior,curr=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
locs=('grove','river','tower','forest','orchard','harbor','meadow','canyon')
class PointerLM(LM):
 def __init__(self,v,dim,ctx,locations):
  super().__init__(v,dim,ctx)
  self.pointer_q=nn.Linear(dim,dim,bias=False);self.pointer_k=nn.Linear(dim,dim,bias=False)
  self.pointer_gate=nn.Linear(dim,1);nn.init.zeros_(self.pointer_gate.weight);nn.init.constant_(self.pointer_gate.bias,-2.)
  self.register_buffer('location_ids',torch.tensor(locations),persistent=False)
 def forward(self,x):
  t=x.shape[1];h=self.emb(x)+self.pos(torch.arange(t,device=x.device))
  h=self.norm(self.blocks(h,mask=self.mask[:t,:t]));logits=self.head(h)
  # Learned causal attention over location-token mentions in the prompt.
  is_location=(x[:,:,None]==self.location_ids).any(-1)
  prefix=(x==3).cumsum(1)==0
  valid=is_location[:,None,:]&prefix[:,None,:]&(~self.mask[:t,:t])[None,:,:]
  scores=self.pointer_q(h)@self.pointer_k(h).transpose(1,2)/(h.shape[-1]**.5)
  weights=scores.masked_fill(~valid,-1e4).softmax(-1)*valid
  mention=(x[:,:,None]==self.location_ids).float()
  copy=weights@mention
  # Zero contribution if no location mention; no parser or answer template.
  delta=4*self.pointer_gate(h).sigmoid()*copy
  logits=logits.clone();logits[:,:,self.location_ids]+=delta
  return logits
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
 path=next(root.rglob(f'vocab-{seed}-balanced.pt'));pin=hashlib.sha256(path.read_bytes()).hexdigest()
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
 random.Random(391).shuffle(broad_test);extra_broad=broad_test[64:192];reserved_broad=broad_test[192:256];broad_test=broad_test[:64]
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
 mempath=next(prior.rglob(f'memory-{seed}-copy.pt'));mpin=hashlib.sha256(mempath.read_bytes()).hexdigest();mc=torch.load(mempath,weights_only=True);assert mc['vocab']==vocab
 mem=AttentiveMemory(len(vocab),ck['dim'],base.emb.weight.detach(),True);mem.load_state_dict(mc['state']);mem.eval();mem.requires_grad_(False);base.requires_grad_(False)
 def pack_prompt(q):
  clauses=q.split('. ')
  if len(clauses)!=5:return None
  ids=[[ix.get(w,1) for w in words(t)] for t in clauses]
  if any(len(v)>16 or not v for v in ids):return None
  return torch.tensor([[v+[0]*(16-len(v)) for v in ids[:4]]]),torch.tensor([ids[4]+[0]*(16-len(ids[4]))])
 # Same punctuation eligibility for positives and hard negatives.
 # Four history clauses followed by a general-language question.
 def mix(history,row):
  need=5-len(row[0].split('. '));prefix=history[0].split('. ')[:need]
  return ('. '.join(prefix)+'. '+row[0],row[1])
 rng=random.Random(seed+43000)
 pos=[r for r in train if pack_prompt(r[0]) is not None]
 neg=[mix(rng.choice(pos),r) for r in broad_train if 1<=len(r[0].split('. '))<=3]
 neg=[r for r in neg if pack_prompt(r[0]) is not None and eligible(r)]
 assert pos and neg
 # Train question-only classifier so context length and punctuation cannot be shortcuts.
 def feats(rows):
  x=torch.zeros((len(rows),len(vocab)))
  for i,(q,a) in enumerate(rows):
   for w in words(q.split('. ')[-1]):x[i,ix.get(w,1)]+=1
  return x
 route=nn.Sequential(nn.Linear(len(vocab),32),nn.Tanh(),nn.Linear(32,1));opt=torch.optim.AdamW(route.parameters(),lr=.003)
 for step in range(400):
  rows=rng.choices(pos,k=24)+rng.choices(neg,k=24);y=torch.tensor([1.]*24+[0.]*24);loss=F.binary_cross_entropy_with_logits(route(feats(rows)).flatten(),y);opt.zero_grad();loss.backward();opt.step()
 @torch.no_grad()
 def genmem(q):
  e,q=pack_prompt(q);h,_,flat,emb,pr=mem.prepare(e,q);a=torch.full((1,1),3);p=[]
  for _ in range(24):
   z,h=mem.decode(a,h,flat,emb,pr);a=z.argmax(-1);p.append(int(a.item()))
   if p[-1]==4:break
  return p
 @torch.no_grad()
 def audit(rows):
  # No target passed to either generation or router; target used only for scoring.
  probs=route(feats(rows)).sigmoid().flatten();lm=hybrid=rule=routed=0
  for i,row in enumerate(rows):
   l=probe(base,row);usable=pack_prompt(row[0]) is not None;mo=genmem(row[0])==enc(*row)[1] if usable else False
   use=usable and probs[i]>=.5;lm+=int(l);hybrid+=int(mo if use else l);rule+=int(mo if usable else l);routed+=int(use)
  return dict(n=len(rows),lm_exact=lm,hybrid_exact=hybrid,punctuation_exact=rule,routed=routed)
 heldq=[r for p in query_audit for r in p]
 testneg=[mix(heldq[i%len(heldq)],r) for i,r in enumerate(broad_test+extra_broad) if 1<=len(r[0].split('. '))<=3]
 testneg=[r for r in testneg if pack_prompt(r[0]) is not None and eligible(r)]
 assert testneg and not set(testneg)&set(neg),(len(testneg),len(neg))
 # Learn which clauses to keep; labels come from synthetic insertion, not answer text.
 def inject(history,row,rng,interleave):
  original=row[0].split('. ');q=original[-1];facts=original[:-1];distractors=history[0].split('. ')[:4-len(facts)]
  parts=[(v,1) for v in facts]
  for d in distractors:
   j=rng.randrange(len(parts)+1) if interleave else 0;parts.insert(j,(d,0))
  return ('. '.join([v for v,_ in parts]+[q]),row[1]),[y for _,y in parts]
 def selector_features(row):
  clauses=row[0].split('. ');x=torch.zeros((4,3*len(vocab)))
  q=set(ix.get(w,1) for w in words(clauses[-1]))
  for j,c in enumerate(clauses[:-1]):
   z=set(ix.get(w,1) for w in words(c))
   for k in z:x[j,k]=1
   for k in q:x[j,len(vocab)+k]=1
   for k in z&q:x[j,2*len(vocab)+k]=1
  return x
 # Train matched selectors on the same examples, with/without same-domain negatives.
 trainset=[r for r in broad_train if 1<=len(r[0].split('. '))<=3]
 sources=[r for r in trainset if len(r[0].split('. '))>=2]
 def training_history(row,rr,hard):
  history=rr.choice(pos)
  if not hard:return history
  # Sample different train-only prompts with question-token overlap.
  q=set(words(row[0].split('. ')[-1]))
  candidates=[v for v in rr.choices(sources,k=12) if v!=row and not set(v[0].split('. ')[:-1])&set(row[0].split('. ')[:-1])]
  if not candidates:return history
  v=max(candidates,key=lambda v:len(q&set(words(v[0].split('. ')[-1]))))
  h=v[0].split('. ')[:-1];hs=history[0].split('. ')
  return ('. '.join((h+hs)[:4]+[hs[-1]]),history[1])
 # Contextual token matching with local convolution and late interaction.
 def token_features(row):
  clauses=row[0].split('. ');parts=[list(ix.get(w,1) for w in words(c))[:16] for c in clauses]
  parts=[p+[0]*(16-len(p)) for p in parts]
  return torch.tensor([[parts[i],parts[-1]] for i in range(4)])
 class TokenSelector(nn.Module):
  def __init__(self):
   super().__init__();self.emb=nn.Embedding(len(vocab),32,padding_idx=0);self.context=nn.Conv1d(32,32,3,padding=1);self.head=nn.Sequential(nn.Linear(98,48),nn.Tanh(),nn.Linear(48,1))
  def forward(self,t):
   mask=t.ne(0);e=self.emb(t);h=self.context(e.reshape(-1,16,32).transpose(1,2)).transpose(1,2).reshape(-1,2,16,32).tanh()+e
   h=F.normalize(h,dim=-1);c,q=h.unbind(1);cm,qm=mask.unbind(1)
   sim=c@q.transpose(1,2);cs=sim.masked_fill(~qm[:,None,:],-1).max(2).values;qs=sim.masked_fill(~cm[:,:,None],-1).max(1).values
   cp=(c*cm[:,:,None]).sum(1)/cm.sum(1,keepdim=True).clamp_min(1);qp=(q*qm[:,:,None]).sum(1)/qm.sum(1,keepdim=True).clamp_min(1)
   return self.head(torch.cat([cp,qp,cp*qp,(cs*cm).sum(1,keepdim=True)/cm.sum(1,keepdim=True).clamp_min(1),(qs*qm).sum(1,keepdim=True)/qm.sum(1,keepdim=True).clamp_min(1)],1))
 def fit_selector(contextual,contrast=False):
  torch.manual_seed(seed+46001)
  model=TokenSelector() if contextual else nn.Sequential(nn.Linear(3*len(vocab),48),nn.Tanh(),nn.Linear(48,1))
  opt=torch.optim.AdamW(model.parameters(),lr=.003);rr=random.Random(seed+46002)
  for step in range(500):
   batch0=[]
   for j in range(32):
    row=rr.choice(trainset);hist=training_history(row,rr,j%2==0);batch0.append(inject(hist,row,rr,True))
   x=torch.cat([(token_features if contextual else selector_features)(row) for row,y in batch0]);y=torch.tensor([v for _,ys in batch0 for v in ys]).float()
   z=model(x).reshape(-1,4);yy=y.reshape(-1,4);loss=F.binary_cross_entropy_with_logits(z,yy)
   if contrast:
    pairmask=(yy[:,:,None]>yy[:,None,:]);margin=F.softplus(1-z[:,:,None]+z[:,None,:])
    loss=loss+.25*(margin*pairmask).sum()/pairmask.sum().clamp_min(1)
   opt.zero_grad();loss.backward();opt.step()
  return model
 def score_selector(selector,row):
  return selector((token_features if isinstance(selector,TokenSelector) else selector_features)(row))
 control=fit_selector(False);candidate=fit_selector(True);ranked=fit_selector(True,True);selector=control
 @torch.no_grad()
 def filter_audit(interleave):
  rng2=random.Random(44002);rows=[inject(heldq[i%len(heldq)],r,rng2,interleave) for i,r in enumerate(broad_test+extra_broad) if 1<=len(r[0].split('. '))<=3]
  rows=[(row,y) for row,y in rows if eligible(row) and pack_prompt(row[0]) is not None]
  assert rows
  raw=filt=oracle=last=joint=keep_tp=keep_fp=keep_fn=0
  for row,y in rows:
   clauses=row[0].split('. ');keep=(score_selector(selector,row).flatten().sigmoid()>=.5).tolist()
   def selected(mask):return ('. '.join([v for v,k in zip(clauses[:-1],mask) if k]+[clauses[-1]]),row[1])
   raw+=probe(base,row);filt+=probe(base,selected(keep));oracle+=probe(base,selected(y));last+=probe(base,selected([0,0,1,1]))
   joint+=int(keep==[bool(v) for v in y]);keep_tp+=sum(a and b for a,b in zip(keep,y));keep_fp+=sum(a and not b for a,b in zip(keep,y));keep_fn+=sum(not a and b for a,b in zip(keep,y))
  return dict(n=len(rows),raw_exact=raw,filtered_exact=filt,oracle_exact=oracle,last_two_exact=last,mask_exact=joint,tp=keep_tp,fp=keep_fp,fn=keep_fn)
 # Integrated inference: route on raw question, select clauses only for the general LM.
 # No gold route, mask, or response provided to either decoder.
 @torch.no_grad()
 def integrated(row,mode):
  q,a=row;usable=pack_prompt(q) is not None
  if not usable:return int(probe(base,row)),False
  choose=bool(route(feats([row])).sigmoid().item()>=.5)
  if choose:return int(genmem(q)==enc(q,a)[1]),True
  clauses=q.split('. ');keep=(score_selector(selector,row).flatten().sigmoid()>=.5).tolist()
  reduced='. '.join([v for v,k in zip(clauses[:-1],keep) if k]+[clauses[-1]])
  return int(probe(base,(reduced,a) if mode=='integrated' else row)),False
 @torch.no_grad()
 def mixed_audit(interleave,related,audit_seed=45002,base_rows=None):
  rng2=random.Random(audit_seed);grows=[r for r in (broad_test+extra_broad if base_rows is None else base_rows) if 1<=len(r[0].split('. '))<=3]
  rows=[]
  for i,r in enumerate(grows):
   history=heldq[i%len(heldq)]
   if related:
    # Harder noise drawn from other held general prompts, not the memory generator.
    candidates=[v for v in grows if v!=r and len(v[0].split('. '))>=2]
    if candidates:
     h=candidates[rng2.randrange(len(candidates))][0].split('. ')[:-1]
     hs=history[0].split('. ');history=('. '.join((h+hs)[:4]+[hs[-1]]),history[1])
   row,y=inject(history,r,rng2,interleave)
   if eligible(row) and pack_prompt(row[0]) is not None:rows.append((row,y))
  assert rows
  examples=[(row,False) for row,_ in rows]+[(r,True) for r in heldq]
  rng2.shuffle(examples)
  result=dict(n=len(examples),general_n=len(rows),memory_n=len(heldq),general_exact=0,memory_exact=0,raw_general_exact=0,raw_memory_exact=0,oracle_general_exact=0,route_correct=0)
  for row,is_memory in examples:
   ok,routed=integrated(row,'integrated');raw,_=integrated(row,'raw')
   result['route_correct']+=int(routed==is_memory)
   result['memory_exact' if is_memory else 'general_exact']+=ok
   result['raw_memory_exact' if is_memory else 'raw_general_exact']+=raw
  for row,y in rows:
   clauses=row[0].split('. ');q='. '.join([v for v,k in zip(clauses[:-1],y) if k]+[clauses[-1]])
   result['oracle_general_exact']+=probe(base,(q,row[1]))
  return result
 reports={}
 for arm,selector in [('bow',control),('token_context',candidate),('token_ranked',ranked)]:
  reports[arm]=dict(mixed=mixed_audit(True,False),related_noise=mixed_audit(True,True),fresh_arrangement=mixed_audit(True,True,48019),new_arrangement=mixed_audit(True,True,49019))
  if len(reserved_broad)>1:reports[arm]['reserved_prompt_slice']=mixed_audit(True,True,49029,reserved_broad)
 # Compare candidate decoder with the same learned router, selector and frozen Eden.
 path2=next(curr.rglob(f'curriculum-{seed}.pt'));pin2=hashlib.sha256(path2.read_bytes()).hexdigest()
 ck2=torch.load(path2,weights_only=True);assert ck2['vocab']==vocab
 before=audit(heldq);selector=ranked;before_mix=mixed_audit(True,True,54029)
 base.load_state_dict(ck2['state']);base.eval()
 after=audit(heldq);after_mix=mixed_audit(True,True,51029)
 print(json.dumps(dict(protocol='genesis-eden-v54-integration',seed=seed,baseline_memory=before,curriculum_memory=after,baseline_mixed=before_mix,curriculum_mixed=after_mix,checkpoint=pin2,promotion=False)),flush=True)
 assert pin2==hashlib.sha256(path2.read_bytes()).hexdigest()
 base.load_state_dict(ck['state']);base.eval()
 report=dict(protocol='genesis-eden-v54-selector-control',seed=seed,arms=reports,query=audit(heldq),broad=audit(broad_test),extra_broad=audit(extra_broad),retention=audit(old_held),baseline_sha256=pin,memory_sha256=mpin,promotion=False,authority=False,scope='equal optimizer updates and matched hard-negative batches; contextual BCE versus contextual BCE plus within-prompt ranking; reserved corpus slice when available, not globally novel prompts')
 print(json.dumps(report),flush=True);assert pin==hashlib.sha256(path.read_bytes()).hexdigest() and mpin==hashlib.sha256(mempath.read_bytes()).hexdigest()
 torch.save(dict(state=ranked.state_dict(),context_control=candidate.state_dict(),control=control.state_dict(),router=route.state_dict(),vocab=vocab,prior_pins=[pin,mpin]),out/f'hard-negative-{seed}.pt')
