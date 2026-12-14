"""V36: query contrastive rehearsal with matched objective ablation, initialized from V35 control.
Synthetic closed-vocabulary research only; no promotion or authority.
"""
import sys,pathlib,torch,random,json,hashlib
from torch.nn import functional as F
from torch import nn
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES,corpus
torch.set_num_threads(2)
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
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
 before=evaluate(base)
 for arm in ('control','contrast'):
  torch.manual_seed(seed+36000)
  rng=random.Random(seed+36001)
  model=LM(len(vocab),ck['dim'],ck['context'])
  missing,unexpected=model.load_state_dict(ck['state'],strict=False);assert not unexpected and all(k.startswith('pointer_') for k in missing)
  opt=torch.optim.AdamW(model.parameters(),lr=.00015,weight_decay=0)
  # Reset stochastic training RNG identically after model construction.
  torch.manual_seed(seed+36002)
  model.train()
  for step in range(480):
   # Train paired contrasts in the same batch; distill on rehearsal only.
   new=[r for _ in range(2) for r in rng.choice(query_train)]+[r for _ in range(2) for r in rng.choice(train_pairs)]
   rows=new+[rng.choice(replay) for _ in range(10)]+[rng.choice(broad_train) for _ in range(6)]
   x,y=batch(rows);z=model(x);mask=y!=-100
   ce_rows=F.cross_entropy(z.reshape(-1,len(vocab)),y.flatten(),ignore_index=-100,reduction='none').reshape_as(y)
   weight=torch.ones_like(ce_rows)
   loc_tokens=torch.tensor([ix[p] for p in locs]);semantic=torch.isin(y[:8],loc_tokens)
   weight[:8]=torch.where(semantic,torch.full_like(weight[:8],4.),weight[:8]);ce=(ce_rows*weight).sum()/(weight*mask).sum()
   with torch.no_grad():teacher=base(x[8:])
   keep=mask[8:]
   kl=F.kl_div(F.log_softmax(z[8:][keep]/2,dim=-1),F.softmax(teacher[keep]/2,dim=-1),reduction='batchmean')*4
   contrasts=[]
   for i in range(0,8,2):
    aidx=torch.nonzero(semantic[i]).flatten();bidx=torch.nonzero(semantic[i+1]).flatten()
    if len(aidx)==1 and len(bidx)==1:
     pa,pb=aidx[0],bidx[0];va,vb=y[i,pa],y[i+1,pb]
     if va!=vb:contrasts.extend([F.softplus(1-z[i,pa,va]+z[i,pa,vb]),F.softplus(1-z[i+1,pb,vb]+z[i+1,pb,va])])
   margin=torch.stack(contrasts).mean() if contrasts else z.sum()*0
   loss=ce+kl+(.5*margin if arm=='contrast' else 0)
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  after=evaluate(model)
  report=dict(protocol='genesis-eden-v36',arm=arm,seed=seed,baseline_sha256=pin,train_pairs=len(train_pairs),steps=480,parameters=sum(p.numel() for p in model.parameters()),before=before,after=after,authority=False,promotion=False,scope='Matched batches, identical architecture and updates; query contrastive objective; synthetic closed vocabulary')
  assert pin==hashlib.sha256(path.read_bytes()).hexdigest()
  print(json.dumps(report),flush=True);(out/f'report-{seed}-{arm}.json').write_text(json.dumps(report,indent=2))
  torch.save(dict(state=model.state_dict(),vocab=vocab,dim=ck['dim'],context=ck['context'],architecture=arm),out/f'vocab-{seed}-{arm}.pt')
