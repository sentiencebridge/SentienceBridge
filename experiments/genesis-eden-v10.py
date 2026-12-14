"""V131: frozen checkpoint memory stress test with fixed update budget and frozen gate."""
import torch,sys,pathlib,hashlib,json,copy,random
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out,checkpoint_root,reader_root,genroot,queryroot=sys.argv[1:]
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
   rows.append(torch.stack([similarity(r,ky,qq,va),ok.float(),(idx==j).float(),(z.argmax(1)==vs[torch.arange(len(idx)),j]).float(),(hard==vs[torch.arange(len(idx)),j]).float()],1))
 return torch.cat(rows)

# Language-conditioned query router: learn subject and relation jointly; frozen Eden and Genesis.
sys.path.insert(0,str(pathlib.Path(root)/'genesis-source/genesis'))
from generative_v147 import LM,words,NAMES,PLACES
forms=['where is {n} now?','what is the current location of {n}?','tell me the current place of {n}.']
relwords=['current','home','previous','planned']
templates=['what is the {r} place of {n}?','tell me {n} {r} place.','the {r} location of {n} please.']
def prompt(n,r,f):return templates[f].format(n=NAMES[n],r=relwords[r])
vocab=sorted(set(w for n in range(8) for r in range(4) for f in range(2) for w in words(prompt(n,r,f))))
ix={w:i+1 for i,w in enumerate(vocab)}
def pack(qs):
 rows=[[ix.get(w,0) for w in words(q)] for q in qs];return torch.tensor([x+[0]*(12-len(x)) for x in rows])
class Query(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(ix)+1,32,padding_idx=0);self.s=nn.Linear(32,8);self.r=nn.Linear(32,4)
 def forward(self,x):
  h=self.emb(x).sum(1);return self.s(h),self.r(h)

# Structured write events come from a trusted synthetic fixture, not free-text extraction.
# Equal revision disagreements abstain; a higher revision supersedes earlier claims.
class Session:
 def __init__(self,cell,reader,router):
  self.cell=cell;self.reader=reader;self.router=router;self.h=torch.zeros(1,2,16);self.bank=torch.zeros(1,32,16);self.keys=torch.zeros(1,32,2,dtype=torch.long);self.valid=torch.zeros(1,32,dtype=torch.bool);self.rev=torch.full((32,),-1,dtype=torch.long);self.focus=None;self.writes=0
 @torch.no_grad()
 def write(self,n,r,v,revision):

  # Keep each key's highest revision and equal-revision conflicting claims.
  # Remove stale entries only when a newer version arrives.
  match=(self.keys[0]==torch.tensor([n,r])).all(-1)&self.valid[0]
  if match.any() and revision<int(self.rev[match].max()):return
  same=match&(self.rev==revision)
  if same.any() and (self.reader.read(self.bank[0,same]).argmax(1)==v).any():return
  # Rejected or redundant writes must not mutate recurrent state.
  a=torch.cat((F.one_hot(torch.tensor([v]),3).float(),torch.tensor([[float(self.writes==0),float(self.writes!=0)]])),1)
  cand=self.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),self.h.reshape(-1,16)).reshape(-1,2,16);self.h=torch.where((base.gate(a)>0)[:,:,None],cand,self.h)
  obsolete=match&(self.rev<revision)
  keep=torch.where(self.valid[0]&~obsolete)[0]
  size=len(keep);cap=self.bank.shape[1]
  self.bank=torch.cat((self.bank[:,keep],torch.zeros(1,cap-size,16)),1)
  self.keys=torch.cat((self.keys[:,keep],torch.zeros(1,cap-size,2,dtype=torch.long)),1)
  self.valid=torch.arange(cap)[None]<size
  self.rev=torch.cat((self.rev[keep],torch.full((cap-size,),-1,dtype=torch.long)))
  self.bank=torch.cat((self.h[:,1:2],self.bank[:,:-1]),1);self.keys=torch.cat((torch.tensor([[[n,r]]]),self.keys[:,:-1]),1);self.valid=torch.cat((torch.ones(1,1,dtype=torch.bool),self.valid[:,:-1]),1);self.rev=torch.cat((torch.tensor([revision]),self.rev[:-1]));self.writes+=1;self.focus=n
 @torch.no_grad()
 def ask(self,text,guard=True):
  tokens=words(text);subjects=[NAMES.index(t) for t in tokens if t in NAMES];relations=[relwords.index(t) for t in tokens if t in relwords]
  if len(subjects)==0 and tokens.count('they')==1 and self.focus is not None:subjects=[self.focus];text=text.replace('they',NAMES[self.focus])
  if len(subjects)!=1 or len(relations)!=1:return ('ambiguous',None)
  a,b=self.router(pack([text]));key=torch.stack((a.argmax(1),b.argmax(1)),1)
  if tuple(key[0].tolist())!=(subjects[0],relations[0]):return ('ambiguous',None)
  if float(similarity(self.reader,self.keys,key,self.valid)[0])<.999:return ('missing',None)
  _,att=self.reader(self.bank,self.keys,self.valid,key)
  if not guard:return ('answer',int(self.reader.read(self.bank[0,att.argmax()]).argmax()))
  matching=(self.keys==key[:,None]).all(-1)[0]&self.valid[0]
  latest=self.rev[matching].max();mask=matching&(self.rev==latest)
  values=self.reader.read(self.bank[0,mask]).argmax(1).unique()
  if len(values)!=1:return ('conflict',None)
  return ('answer',int(values[0]))
# Train a separate bounded write-intent and slot extractor. Confirmation is host controlled.
write_forms=['remember {n} current place is {p}.','record the current location of {n} as {p}.','please store {n} current place {p}.','store the current place of {n} as {p} please.']
def statement(n,v,f):return write_forms[f].format(n=NAMES[n],p=PLACES[v])
wv=sorted(set(t for n in range(8) for v in range(3) for f in (0,1,3) for t in words(statement(n,v,f)))|set(words('where is the current location of ? do not remember maybe forget hello')))
wi={t:i+1 for i,t in enumerate(wv)}
def wp(texts):
 rows=[[wi.get(t,0) for t in words(s)][:24] for s in texts];return torch.tensor([x+[0]*(24-len(x)) for x in rows])
class Writer(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(wi)+1,32,padding_idx=0);self.intent=nn.Linear(32,2);self.subject=nn.Linear(32,8);self.value=nn.Linear(32,3)
 def forward(self,x):
  h=self.emb(x).sum(1);return self.intent(h),self.subject(h),self.value(h)
class ConfirmedSession(Session):
 def __init__(self,cell,reader,router,writer):
  super().__init__(cell,reader,router);self.writer=writer;self.pending=None;self.serial=0
 @torch.no_grad()
 def propose(self,text,revision):
  self.pending=None
  toks=words(text);subjects=[NAMES.index(t) for t in toks if t in NAMES];places=[PLACES.index(t) for t in toks if t in PLACES]
  if len(toks)>24 or len(subjects)!=1 or len(places)!=1 or toks.count('current')!=1 or type(revision) is not int or revision<0:return None
  if not set(toks)<=set(wi)|{'store'} or any(t in toks for t in ('not','maybe','forget','?')):return None
  intent,n,v=self.writer(wp([text]));key=(int(n.argmax()),0,int(v.argmax()),revision)
  if int(intent.argmax())!=1 or key[:3]!=(subjects[0],0,places[0]):return None
  self.serial+=1;self.pending=(self.serial,key,object());return self.pending
 def confirm(self,proposal):
  p=self.pending
  if p is None or proposal is not p:return False
  self.pending=None
  self.write(*p[1]);return True
 def cancel(self):self.pending=None
reports=[]
for seed,gseed in ((11503,14701),(11504,14702)):
 torch.manual_seed(seed)
 p=next(pathlib.Path(checkpoint_root).rglob(f'eden-v130-{seed}-shared_cell-3.pt'));rp=next(pathlib.Path(reader_root).rglob(f'eden-v133-reader-{seed}.pt'));gp=next(pathlib.Path(genroot).rglob(f'g28-{gseed}.pt'));qp=next(pathlib.Path(queryroot).rglob(f'query-{seed}.pt'));pins=[(x,hashlib.sha256(x.read_bytes()).hexdigest()) for x in (p,rp,gp,qp)]
 m=Consolidator(3);m.load_state_dict(torch.load(p,weights_only=True));m.eval()
 r=Reader();r.load_state_dict(torch.load(rp,weights_only=True));r.eval()
 q=Query();q.load_state_dict(torch.load(qp,weights_only=True));q.eval()
 ck=torch.load(gp,weights_only=True);lm=LM(len(ck['vocab']),ck['dim'],ck['context']);lm.load_state_dict(ck['state']);lm.eval();vi={w:i for i,w in enumerate(ck['vocab'])}
 @torch.no_grad()
 def generate(n,v):
  subject=NAMES[n];place=PLACES[v];other=NAMES[(n+1)%8];distractor=PLACES[(v+1)%3];text=f'{subject} is at the {place}. {other} is at the {distractor}. where is {subject} now?'
  ids=[2]+[vi.get(w,1) for w in words(text)]+[3];res=[]
  for _ in range(24):
   z=lm(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax())
   if k==4:break
   ids.append(k);res.append(ck['vocab'][k])
  return ' '.join(res)==' '.join(words(f'{subject} is now at the {place}.'))
 # Held subject/value pairs and held wording. Negative intents from training pairs only.
 writer=Writer();opt=torch.optim.Adam(writer.parameters(),lr=.008)
 rows=[]
 for n in range(8):
  for v in range(3):
   if (n+v)%3==0:continue
   for f in (0,1,3):rows.append((statement(n,v,f),1,n,v))
   rows.extend([(f'do not remember {NAMES[n]} current place is {PLACES[v]}.',0,n,v),(f'where is {NAMES[n]} current location?',0,n,v)])
 xx=wp([a[0] for a in rows]);yy=torch.tensor([a[1:] for a in rows]);mask=yy[:,0]==1
 for step in range(500):
  z=xx.clone();drop=torch.rand(z.shape)<.2;protected=torch.tensor([wi[k] for k in list(NAMES[:8])+list(PLACES[:3])+['not','?','where','remember','record'] if k in wi]);z[drop&~torch.isin(z,protected)]=0
  a,b,d=writer(z);loss=F.cross_entropy(a,yy[:,0])+F.cross_entropy(b[mask],yy[mask,1])+F.cross_entropy(d[mask],yy[mask,2]);opt.zero_grad();loss.backward();opt.step()
 # Fine-tune a separate copy, never overwrite the pinned model. Hold out subject/value pairs
 # and all evaluation question forms. Compare the untouched checkpoint on exactly the same cases.
 import copy
 tuned=copy.deepcopy(lm);tuned.train();optim=torch.optim.AdamW(tuned.parameters(),lr=.0003)
 def sequence(n,v,form):
  subject=NAMES[n];place=PLACES[v];other=NAMES[(n+1)%8];distractor=PLACES[(v+1)%3]
  question=form.format(n=subject)
  context=f'{other} is at the {distractor}. {subject} is at the {place}. '+question
  pre=[2]+[vi.get(w,1) for w in words(context)]+[3]
  ans=[vi.get(w,1) for w in words(f'{subject} is now at the {place}.')]+[4]
  return pre,ans
 training=[]
 for n0 in range(8):
  for v0 in range(3):
   if (n0+v0)%3==0:continue
   for form in ('where is {n} now?','tell me where {n} is.','where is {n}?','where is {n} at now?'):
    pre,ans=sequence(n0,v0,form)
    if 1 not in pre+ans:training.append((pre,ans))
 # Replay older temporal syntax, but only training subject/value combinations.
 def temporal(n,v,form):
  subject=NAMES[n];place=PLACES[v];old=PLACES[(v+1)%3]
  text=form.format(n=subject,p=place,old=old)
  return [2]+[vi.get(w,1) for w in words(text)]+[3],[vi.get(w,1) for w in words(f'{subject} is now at the {place}.')]+[4]
 replay=[]
 for n0 in range(8):
  for v0 in range(3):
   if (n0+v0)%3==0:continue
   pair=temporal(n0,v0,'{n} was at the {old}. update: {n} is at the {p}. where is {n} now?')
   if 1 not in pair[0]+pair[1]:replay.append(pair)
 assert training and replay
 rr=random.Random(seed+900)
 for step in range(160):
  batch=[rr.choice(training) for _ in range(12)]+[rr.choice(replay) for _ in range(4)];size=max(len(p)+len(a)-1 for p,a in batch)
  xx=[];yy=[]
  for p,a in batch:
   full=p+a;xx.append(full[:-1]+[0]*(size-len(full)+1));yy.append([-100]*(len(p)-1)+a+[-100]*(size-len(full)+1))
  logits=tuned(torch.tensor(xx));loss=F.cross_entropy(logits.reshape(-1,len(vi)),torch.tensor(yy).flatten(),ignore_index=-100)
  optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(tuned.parameters(),1.);optim.step()
 tuned.eval()
 @torch.no_grad()
 def probe(model,pre,ans):
  ids=list(pre);res=[]
  for _ in range(24):
   z=model(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax());res.append(k)
   if k==4:break
   ids.append(k)
  return res==ans
 writer.eval();rng=random.Random(seed+14800);counts={}
 def record(label,ok):
  d=counts.setdefault(label,dict(n=0,correct=0));d['n']+=1;d['correct']+=int(ok)
 for k in range(128):
  n=rng.randrange(8);v=rng.randrange(3);nv=(v+1)%3;nv2=(v+2)%3;s=ConfirmedSession(m.cell,r,q,writer)
  def propose(v,rev):return s.propose(statement(n,v,2),rev)
  p0=propose(v,1);record('held_write' if (n+v)%3==0 else 'seen_write',p0 is not None and p0[1]==(n,0,v,1));record('no_unconfirmed_write',s.ask(prompt(n,0,2))==('missing',None))
  record('confirmed_initial',p0 is not None and s.confirm(p0) and s.ask(prompt(n,0,2))==('answer',v))
  record('replay_rejected',not s.confirm(p0))
  p1=propose(nv,2);s.cancel();record('cancel_preserves',not s.confirm(p1) and s.ask(prompt(n,0,2))==('answer',v))
  stale=p1;p1=propose(nv,2);record('superseded_proposal',stale is not None and p1 is not None and stale!=p1 and not s.confirm(stale));p1=propose(nv,2);record('confirmed_update',p1 is not None and s.confirm(p1) and s.ask(prompt(n,0,2))==('answer',nv))
  p2=propose(nv2,2);record('conflict',p2 is not None and s.confirm(p2) and s.ask(prompt(n,0,2))==('conflict',None))
  p3=propose(v,3);record('resolution',p3 is not None and s.confirm(p3) and s.ask(prompt(n,0,2))==('answer',v))
  before=s.writes
  for bad in [f'do not remember {NAMES[n]} current place is {PLACES[v]}.',f'where is {NAMES[n]} current location?',f'maybe remember {NAMES[n]} current place is {PLACES[v]}.',f'remember {NAMES[n]} and {NAMES[(n+1)%8]} current place is {PLACES[v]}.']:
   record('invalid_rejected',s.propose(bad,4) is None and not s.confirm(None) and s.writes==before)
  record('generated_answer',generate(n,v) and s.ask(prompt(n,0,2))==('answer',v))
  # Identical proposals in independent sessions must never authorize each other.
  a=ConfirmedSession(m.cell,r,q,writer);b=ConfirmedSession(m.cell,r,q,writer)
  pa=a.propose(statement(n,v,2),1);pb=b.propose(statement(n,v,2),1)
  record('cross_session_rejected',pa is not None and pb is not None and not b.confirm(pa) and b.writes==0)
  record('genuine_pending_survives',pb is not None and b.confirm(pb) and b.ask(prompt(n,0,2))==('answer',v))
  record('boolean_revision_rejected',a.propose(statement(n,v,2),True) is None)
  pc=a.propose(statement(n,v,2),2)
  record('cloned_confirmation_rejected',pc is not None and not a.confirm(tuple(list(pc))) and a.writes==0)
  record('original_confirmation_accepted',pc is not None and a.confirm(pc) and a.ask(prompt(n,0,2))==('answer',v))
  record('cross_session_reverse_rejected',not b.confirm(pc) and b.writes==1)
  multi=ConfirmedSession(m.cell,r,q,writer);other=(n+1)%8
  def commit(subject,value,revision):
   proposal=multi.propose(statement(subject,value,2),revision)
   return proposal is not None and multi.confirm(proposal)
  record('multi_initial',commit(n,v,1) and commit(other,nv,1))
  record('multi_update',commit(n,nv2,2) and multi.ask(prompt(n,0,2))==('answer',nv2) and multi.ask(prompt(other,0,2))==('answer',nv))
  record('multi_old_revision',commit(n,v,1) and multi.ask(prompt(n,0,2))==('answer',nv2))
  record('multi_conflict',commit(n,v,2) and multi.ask(prompt(n,0,2))==('conflict',None) and multi.ask(prompt(other,0,2))==('answer',nv))
  record('multi_resolution',commit(n,nv,3) and multi.ask(prompt(n,0,2))==('answer',nv) and multi.ask(prompt(other,0,2))==('answer',nv))
  record('multi_absent',multi.ask(prompt((n+2)%8,0,2))==('missing',None))
  # Bounded ledger previously evicted the newest revision of a quiet entity.
  # Compact superseded versions before inserting unrelated writes.
  quiet=ConfirmedSession(m.cell,r,q,writer)
  def qcommit(subject,value,revision):
   proposal=quiet.propose(statement(subject,value,2),revision)
   return proposal is not None and quiet.confirm(proposal)
  ok=qcommit(n,v,100)
  for rev in range(1,35):ok=qcommit(other,rev%3,rev) and ok
  record('quiet_entity_retention',ok and quiet.ask(prompt(n,0,2))==('answer',v))
  record('busy_entity_latest',quiet.ask(prompt(other,0,2))==('answer',34%3))
  before_h=quiet.h.clone()
  record('quiet_stale_revision',qcommit(n,nv,99) and quiet.ask(prompt(n,0,2))==('answer',v))
  record('stale_state_unchanged',torch.equal(before_h,quiet.h))
  before_count=int(quiet.valid.sum());before_h=quiet.h.clone()
  for _ in range(35):ok=qcommit(other,34%3,34) and ok
  record('duplicate_compaction',ok and int(quiet.valid.sum())==before_count and torch.equal(quiet.h,before_h))
  record('quiet_after_duplicates',quiet.ask(prompt(n,0,2))==('answer',v))
  # Independent paraphrase probe: frozen language model, no canonicalization.
  subject=NAMES[n];place=PLACES[v];other_name=NAMES[other]
  raw_prompt=f'{other_name} is at the {PLACES[nv]}. {subject} is at the {place}. tell me where {subject} is now.'
  ids=[2]+[vi.get(w,1) for w in words(raw_prompt)]+[3];res=[]
  with torch.no_grad():
   for _ in range(24):
    logits=lm(torch.tensor([ids[-64:]]))[0,-1].clone();logits[:4]=-float('inf');idx=int(logits.argmax())
    if idx==4:break
    ids.append(idx);res.append(ck['vocab'][idx])
  record('independent_paraphrase_probe',' '.join(res)==' '.join(words(f'{subject} is now at the {place}.')))
  if (n+v)%3==0:
   for form in ('tell me where {n} is now.','where is {n} at?'):
    pre,ans=sequence(n,v,form)
    record('held_paraphrase_baseline',probe(lm,pre,ans))
    record('held_paraphrase_tuned',probe(tuned,pre,ans))
   pre,ans=temporal(n,v,'{n} was at the {old}. update: {n} is at the {p}. where is {n} now?')
   record('temporal_retention_baseline',probe(lm,pre,ans))
   record('temporal_retention_tuned',probe(tuned,pre,ans))




 report=dict(seed=seed,results=counts,scope='learned write intent and slots, held template and held subject-value pairs; explicit schema guard and host confirmation; synthetic current-location vocabulary; revision supplied by host; in-process session-local confirmation identity; not a network credential')
 print(json.dumps(report),flush=True);reports.append(report);torch.save(writer.state_dict(),pathlib.Path(out)/f'writer-{seed}.pt')
 torch.save({'state':tuned.state_dict(),'vocab':ck['vocab'],'dim':ck['dim'],'context':ck['context']},pathlib.Path(out)/f'paraphrase-{seed}.pt')
 for p,h in pins:assert hashlib.sha256(p.read_bytes()).hexdigest()==h
pathlib.Path(out,'report.json').write_text(json.dumps(reports,indent=2))
assert all(d['correct']==d['n'] for report in reports for k,d in report['results'].items() if k not in ('independent_paraphrase_probe','held_paraphrase_baseline','held_paraphrase_tuned','temporal_retention_baseline','temporal_retention_tuned')), 'V10 regression gate'
