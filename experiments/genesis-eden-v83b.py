"""Frozen representations. Same three-way write task with different attention features."""
import torch,sys,pathlib,hashlib,json,copy,random
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out,checkpoint_root,reader_root,genesisroot=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from interference_v39c import HardTrain
ep=next(pathlib.Path(edenroot).rglob('v39c-3701.pt'));pin=hashlib.sha256(ep.read_bytes()).hexdigest()
base=HardTrain();base.load_state_dict(torch.load(ep,weights_only=True));base.eval()
def episode(seed,n,length,rate=.35):
 g=torch.Generator().manual_seed(seed);initial=torch.randint(3,(n,),generator=g);current=initial.clone();previous=initial.clone();older=initial.clone();oldest=initial.clone();fourth=initial.clone();events=[]
 for t in range(length+1):
  v=initial if t==0 else torch.randint(3,(n,),generator=g);w=torch.zeros(n,dtype=torch.bool) if t==0 else torch.rand(n,generator=g)<(rate[t%len(rate)] if isinstance(rate,list) else rate)
  fourth=torch.where(w,oldest,fourth);oldest=torch.where(w,older,oldest);older=torch.where(w,previous,older);previous=torch.where(w,current,previous);current=torch.where(w,v,current);events.append(torch.cat((F.one_hot(v,3).float(),torch.full((n,1),float(t==0)),w.float()[:,None]),1))
 return torch.stack(events,1),torch.stack((initial,current,(initial+current)%3,(current-initial)%3,previous,older,oldest,fourth),1)
class Consolidator(nn.Module):
 def __init__(self,extra=False):
  super().__init__();self.extra=extra;self.cell=copy.deepcopy(base.cell);self.head=nn.ModuleList([nn.Sequential(nn.Linear(32+16*extra,32),nn.Tanh(),nn.Linear(32,3)) for _ in range(8)])
 def forward(self,x,task):
  n=x.size(0);h=torch.zeros(n,2,16);prev=torch.zeros(n,16);prev2=torch.zeros(n,16);prev3=torch.zeros(n,16)
  for a in x.unbind(1):
   cand=self.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
   with torch.no_grad():mask=(base.gate(a)>0)[:,:,None]
   if self.extra==3:prev3=torch.where(a[:,3:4]>0,cand[:,1],torch.where(a[:,4:5]>0,prev2,prev3))
   if self.extra>=2:prev2=torch.where(a[:,3:4]>0,cand[:,1],torch.where(a[:,4:5]>0,prev,prev2))
   if self.extra:prev=torch.where(a[:,3:4]>0,cand[:,1],torch.where(a[:,4:5]>0,h[:,1],prev))
   h=torch.where(mask,cand,h)
  return torch.stack([head(torch.cat([h.flatten(1)]+([prev] if self.extra else [])+([prev2] if self.extra>=2 else [])+([prev3] if self.extra==3 else []),1)) for head in self.head],1)[torch.arange(n),task]
# Content addressing: subject and relation key, independent frozen recurrent value representation.
# A bounded ledger supplies keys and validity; latest matching write is supervised.
class Reader(nn.Module):
 def __init__(self):
  super().__init__();self.subject=nn.Embedding(12,16);self.relation=nn.Embedding(4,16);self.read=nn.Linear(16,3);self.scale=nn.Parameter(torch.tensor(2.))
 def forward(self,bank,keys,valid,q):
  k=F.normalize(torch.cat((self.subject(keys[:,:,0]),self.relation(keys[:,:,1])),dim=-1),dim=-1)
  query=F.normalize(torch.cat((self.subject(q[:,0]),self.relation(q[:,1])),dim=-1),dim=-1)
  score=(k*query[:,None]).sum(-1)*self.scale.exp().clamp(max=100)-torch.arange(bank.shape[1]).float()[None]*.12
  a=score.masked_fill(~valid,-1e4).softmax(-1);return self.read((a[:,:,None]*bank).sum(1)),a
@torch.no_grad()
def history(cell,seed,n,length,rate,cap=32):
 g=torch.Generator().manual_seed(seed);bank=torch.zeros(n,cap,16);keys=torch.zeros(n,cap,2,dtype=torch.long);values=torch.zeros(n,cap,dtype=torch.long);valid=torch.zeros(n,cap,dtype=torch.bool);h=torch.zeros(n,2,16)
 for t in range(length+1):
  v=torch.randint(3,(n,),generator=g);s=torch.randint(12,(n,),generator=g);r=torch.randint(4,(n,),generator=g);w=torch.ones(n,dtype=torch.bool) if t==0 else torch.rand(n,generator=g)<rate
  a=torch.cat((F.one_hot(v,3).float(),torch.full((n,1),float(t==0)),(w&(t!=0)).float()[:,None]),1)
  cand=cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16);h=torch.where((base.gate(a)>0)[:,:,None],cand,h)
  bank=torch.where(w[:,None,None],torch.cat((h[:,1:2],bank[:,:-1]),1),bank);keys=torch.where(w[:,None,None],torch.cat((torch.stack((s,r),1)[:,None],keys[:,:-1]),1),keys);values=torch.where(w[:,None],torch.cat((v[:,None],values[:,:-1]),1),values);valid=torch.where(w[:,None],torch.cat((torch.ones(n,1,dtype=torch.bool),valid[:,:-1]),1),valid)
 return bank,keys,valid,values
def target(keys,valid,q):
 hit=(keys==q[:,None]).all(-1)&valid
 return hit.long().argmax(-1),hit.any(-1)
# Freeze V133 reader. Compare soft value mixing and hard-selected value decoding.
# Calibrate a similarity threshold on separate synthetic histories containing absent keys.
def similarity(r,keys,q,valid):
 k=F.normalize(torch.cat((r.subject(keys[:,:,0]),r.relation(keys[:,:,1])),dim=-1),dim=-1)
 z=F.normalize(torch.cat((r.subject(q[:,0]),r.relation(q[:,1])),dim=-1),dim=-1)
 return (k*z[:,None]).sum(-1).masked_fill(~valid,-1).max(-1).values
def query_batch(r,bk,ky,va,vs):
 q=torch.tensor(list(__import__('itertools').product(range(12),range(4))))
 rows=[]
 with torch.no_grad():
  for key in q:
   qq=key[None].expand(bk.size(0),-1);j,ok=target(ky,va,qq);z,a=r(bk,ky,va,qq);idx=a.argmax(1);hard=r.read(bk[torch.arange(len(idx)),idx]).argmax(1)
   exactidx=j;exactval=r.read(bk[torch.arange(len(j)),exactidx]).argmax(1)
   rows.append(torch.stack([similarity(r,ky,qq,va),ok.float(),(idx==j).float(),(z.argmax(1)==vs[torch.arange(len(idx)),j]).float(),(hard==vs[torch.arange(len(idx)),j]).float(),(exactval==vs[torch.arange(len(idx)),j]).float()],1))
 return torch.cat(rows)

# Frozen actual Genesis G45 representations and Eden V130/V133 latent values.
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES
out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
places=['grove','river','tower']
for seed,gs,trial in [(s,g,t) for s,g in [(11503,14701),(11504,14702)] for t in (0,1,2)]:
 torch.manual_seed(gs+6300)
 p=next(pathlib.Path(checkpoint_root).rglob(f'eden-v130-{seed}-shared_cell-3.pt'))
 rp=next(pathlib.Path(reader_root).rglob(f'eden-v133-reader-{seed}.pt'))
 gp=next(pathlib.Path(genesisroot).rglob(f'contrastive_replay-{gs}.pt'))
 pins={str(k):hashlib.sha256(k.read_bytes()).hexdigest() for k in (p,rp,gp)}
 m=Consolidator(3);m.load_state_dict(torch.load(p,weights_only=True));m.eval()
 r=Reader();r.load_state_dict(torch.load(rp,weights_only=True));r.eval()
 ck=torch.load(gp,weights_only=True);v=ck['vocab'];ix={w:i for i,w in enumerate(v)}
 lm=LM(len(v),ck['dim'],ck['context']);lm.load_state_dict(ck['state']);lm.eval()
 for net in (m,r,lm):net.requires_grad_(False)
 # Read the exact V82 adapter for each parent and initialization.
 model=next(pathlib.Path('/tmp/bridge').rglob(f'bridge-{gs}-{trial}-lexical_keys.pt'))
 state=torch.load(model,weights_only=True)
 assert state['pins']==pins and state['mode']=='lexical_keys'
 write=nn.Sequential(nn.Linear(2*ck['dim'],48),nn.Tanh(),nn.Linear(48,16))
 att=nn.Linear(ck['dim'],1)
 write.load_state_dict(state['write']);att.load_state_dict(state['attention'])
 weight=state['pool_weight']
 @torch.no_grad()
 def classify(phrases):
  ids=[[2]+[ix[w] for w in words(q)]+[3] for q in phrases]
  width=max(map(len,ids));assert width<=ck['context']
  x=torch.tensor([row+[0]*(width-len(row)) for row in ids])
  lex=lm.emb(x);h=lm.norm(lm.blocks(lex+lm.pos(torch.arange(width)),mask=lm.mask[:width,:width]))
  last=h[torch.arange(len(x)),x.ne(0).sum(1)-1]
  scores=att(lex).squeeze(-1).masked_fill(x.eq(0),-1e4).softmax(-1)
  pooled=(lex*scores[:,:,None]).sum(1)
  return r.read(write(torch.cat([last,torch.lerp(last,pooled,weight)],1))).softmax(-1)
 # Learn a sentence selector over frozen, pre-context token embeddings.
 # It sees segmented observations and the complete question, with no name index.
 def enc_rows(rows):
  ids=[[ix[w] for w in words(row)] for row in rows]
  width=max(map(len,ids))
  return torch.tensor([row+[0]*(width-len(row)) for row in ids])
 @torch.no_grad()
 def match_features(data):
  queries=enc_rows([q for events,q,y in data])
  docs=enc_rows([e for events,q,y in data for e in events])
  n=len(data);k=len(data[0][0])
  features=F.normalize(lm.emb(queries),dim=-1)
  keys=F.normalize(lm.emb(docs),dim=-1)
  scores=features[:,None]@keys.view(n,k,*keys.shape[1:]).transpose(2,3)
  # Softmax will learn which question terms discriminate subjects.
  best=scores.masked_fill(docs.view(n,k,1,-1)==0,-1e4).amax(-1)
  return features,queries.ne(0),best
 torch.manual_seed(gs+8231+100*trial)
 selector=nn.Sequential(nn.Linear(ck['dim'],16),nn.Tanh(),nn.Linear(16,1))
 scale=nn.Parameter(torch.tensor(1.))
 def infer(f,m,best):
  attention=selector(f).squeeze(2).masked_fill(~m,-1e4).softmax(1)
  return (best*attention[:,None]).sum(2)*scale.exp().clamp(max=40)
 path=next(pathlib.Path('/tmp/selectors').rglob(f'selector-{gs}-{trial}.pt'))
 packed=torch.load(path,weights_only=True)
 assert packed['parent']==hashlib.sha256(model.read_bytes()).hexdigest()
 selector.load_state_dict(packed['state']);selector.eval()
 scale=packed['scale']
 # Previously unseen repeated updates, plus an absent subject for every history.
 # Separate calibration people from evaluation query subjects.
 def streams(held):
  gen=random.Random(824333 if held else 824111);data=[];idx=[]
  for i in range(128):
   target,absent=gen.sample(NAMES[6:] if held else NAMES[:4],2)
   last,first,other=gen.sample(range(3),3)
   filler=gen.choice(NAMES[:6] if held else NAMES[4:6])
   def sentence(name,x):
    return (f'now at the {places[x]} is {name}.' if gen.randrange(2) else
            f'{name} is now at the {places[x]}.')
   docs=[sentence(target,first),sentence(target,last)]
   pos=gen.randrange(3);docs.insert(pos,sentence(filler,other))
   for subject in [target,absent]:
    text=f'where is {subject} now?' if not held else f'where now is {subject}?'
    data.append((docs,text,last if subject==target else -1))
    idx.append((1 if pos==2 else 2) if subject==target else -1)
  return data,torch.tensor(idx)
 with torch.no_grad():
  cal,ct=streams(False);test,tt=streams(True)
  # Raw scores retain absence evidence that normalized weights would erase.
  # Choose the threshold for slot membership on the seen people only.
  cs=infer(*match_features(cal))
  neg=cs[ct<0].max().item()
  pos=cs[ct>=0].max(1).values.min().item()
  threshold=neg+max(1e-5,(pos-neg)*.5)

 # Independent copy head, trained only on statements with four seen names.
 # Positions are restricted to the frozen three-place vocabulary. The
 # question, ground truth, timestamp and selected sentence index are excluded.
 def pointer_inputs(phrases):
  with torch.no_grad():
   ids=enc_rows(phrases)
   allowed=torch.isin(ids,torch.tensor([ix[w] for w in places]))
   idxs=torch.zeros_like(ids)
   for j,w in enumerate(places):idxs[ids==ix[w]]=j
   emb=lm.emb(F.pad(ids,(2,2)))
   context=torch.cat([emb[:,d:d+ids.size(1)] for d in (0,1,3,4)],2)
   assert allowed.any(1).all()
   return context,allowed,idxs
 def copy_probs(data):
  x,mask,idx=data
  attn=copy_head(x).squeeze(2).masked_fill(~mask,-1e4).softmax(-1)
  return torch.zeros(len(x),3).scatter_add(1,idx,attn)
 torch.manual_seed(83000+gs+trial*83)
 copy_head=nn.Linear(4*ck['dim'],1)
 optimizer=torch.optim.AdamW(copy_head.parameters(),lr=.05)
 samples=[(f'{n} moved from the {a} to the {b}.',j) for n in NAMES[:4]
          for a in places for j,b in enumerate(places) if a!=b]
 tr=pointer_inputs([s for s,y in samples])
 for step in range(60):
  loss=F.nll_loss(copy_probs(tr).clamp_min(1e-12).log(),torch.tensor([y for s,y in samples]))
  optimizer.zero_grad();loss.backward();optimizer.step()
 # Serialise into a single text stream and restore boundaries from punctuation.
 # Synthetic timestamps are explicit metadata. Chronology is a rule.
 # Unknown words are given consistent local aliases in encounter order.
 def parse(raw,query):
  import re
  aliases={}
  def alias(match):
   t=match[0]
   if t in ix:return t
   if t not in aliases:aliases[t]=NAMES[4+len(aliases)]
   return aliases[t]
  docs=[];times=[]
  for item in raw.split('.'):
   if not item.strip():continue
   time,body=item.strip().split(':',1)
   docs.append(re.sub('[a-z]+',alias,body.strip())+'.');times.append(int(time))
  query=re.sub('[a-z]+',alias,query)
  return docs,query,times
 def challenge(reverse=False):
  rng=random.Random(831772)
  items=[];indices=[];times=[];seen=set()
  while len(items)<384:
   person,other,absent=rng.sample(['tavi','linor','pavo','sela','nemi','yori','venna','teo'],3)
   a,b,c=rng.sample(places,3)
   events=[(1,f'{person} is at the {a}.'),(2,f'now at the {c} is {other}.'),
           (3,(f'to the {b} moved {person} from the {a}.' if reverse else f'{person} moved from the {a} to the {b}.'))]
   rng.shuffle(events)
   raw=' '.join(f'{t}: {s}' for t,s in events)
   if raw in seen:continue
   seen.add(raw)
   for name in (person,absent):
    docs,q,ts=parse(raw,f'where now is {name}?')
    items.append((docs,q,places.index(b) if name==person else -1))
    indices.append(ts.index(3) if name==person else -1);times.append(ts)
  return items,torch.tensor(indices),torch.tensor(times)
 @torch.no_grad()
 def compare(rows,truth,clock):
  scores=infer(*match_features(rows));mask=scores>=threshold
  doc_order=torch.where(mask,torch.arange(3),-1).max(1).values
  chosen=clock.masked_fill(~mask,-1).argmax(1)
  accepted=mask.any(1);present=truth>=0
  gold=torch.tensor([y for e,q,y in rows])
  docs=[doc for s,q,y in rows for doc in s]
  values=classify(docs).view(len(rows),3,3)
  copied=copy_probs(pointer_inputs(docs)).view(len(rows),3,3)
  ids=torch.arange(len(rows))
  reached=accepted&present
  good=chosen.eq(truth)&reached
  def stats(pr):
   pred=pr[ids,chosen]
   correct=pred.argmax(1)==gold
   return dict(correct=int((correct&reached).sum()),read_errors=int((good&~correct).sum()),
       brier=float(((pred[present]*accepted[present,None]-F.one_hot(gold[present],3))**2).sum(1).mean()+(~accepted[present]).float().mean()))
  return dict(present=int(present.sum()),absent=int((~present).sum()),accepted=int(reached.sum()),
      false_accept=int((accepted&~present).sum()),selected=int(good.sum()),
      ordered_by_text=int((reached&doc_order.eq(truth)).sum()),frozen=stats(values),pointer=stats(copied))
 replay=compare(test,tt,torch.arange(3).expand(len(test),-1))
 fresh=compare(*challenge())
 reverse=compare(*challenge(True))
 print(json.dumps(dict(protocol='bridge-v83b-order',seed=gs,trial=trial,replay=replay,fresh=fresh,reverse=reverse,
  scope='Paired fronted destination versus ordinary source-first order, plus V82d replay. 192 distinct fresh synthetic histories per fit, shared across fits. New aliases map to existing tokens. Boundaries, timestamps and three location words supplied by rules. Conditional on present, Brier includes decline as fourth class. No deployment.')),flush=True)
 assert all(hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()==v for k,v in pins.items())
