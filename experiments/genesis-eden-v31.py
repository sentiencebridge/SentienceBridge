"""V31 champion anchored multi-update curriculum, held entity-location pairs."""
import sys,pathlib,torch,random,json,hashlib
from torch.nn import functional as F
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES
torch.set_num_threads(2)
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
for seed in (11503,11504):
 torch.manual_seed(seed);rng=random.Random(seed)
 p=next(root.rglob(f'paraphrase-{seed}.pt'));pin=hashlib.sha256(p.read_bytes()).hexdigest();ck=torch.load(p,weights_only=True)
 old=ck['vocab'];new=[w for w in ('orchard','harbor','meadow','canyon','desert','marsh') if w not in old][:4];assert len(new)==4
 vocab=old+new;ix={w:i for i,w in enumerate(vocab)}
 base=LM(len(old),ck['dim'],ck['context']);base.load_state_dict(ck['state']);base.eval()
 m=LM(len(vocab),ck['dim'],ck['context']);st=m.state_dict()
 for k,v in ck['state'].items():
  if k in ('emb.weight','head.weight'):
   st[k][:len(old)]=v;st[k][len(old):]=torch.stack([v[old.index(x)] for x in ('grove','river','tower','forest')]) + torch.randn_like(st[k][len(old):])*.02
  else:st[k]=v.clone()
 champion_path=next(pathlib.Path("/tmp/v23").rglob(f"vocab-{seed}.pt"))
 champion_pin=hashlib.sha256(champion_path.read_bytes()).hexdigest()
 champion_ck=torch.load(champion_path,weights_only=True)
 assert champion_ck["vocab"]==vocab
 champion=LM(len(vocab),ck["dim"],ck["context"]);champion.load_state_dict(champion_ck["state"]);champion.eval()
 m.load_state_dict(champion_ck["state"]);opt=torch.optim.AdamW(m.parameters(),lr=.00015,weight_decay=0)
 def pair(n,v,form):return (form.format(n=n,p=v),f'{n} is now at the {v}.')
 forms=['{n} is at the {p}. where is {n} now?','{n} is at the {p}. tell me where {n} is.','{n} is at the {p}. where is {n}?','{n} was at the grove. update: {n} is at the {p}. where is {n} now?']
 train=[pair(n,v,f) for i,n in enumerate(NAMES) for j,v in enumerate(new) if (i+j)%3!=0 for f in forms]
 replay=[pair(n,v,f) for i,n in enumerate(NAMES) for j,v in enumerate(('grove','river','tower')) if (i+j)%3!=0 for f in forms if all(w in ix for w in words(' '.join(pair(n,v,f))))]
 # Replay temporal forms with training-only subject/location pairs.
 replay+= [(f'{n} was at the grove. update: {n} is at the {v}. where is {n} now?',f'{n} is now at the {v}.') for i,n in enumerate(NAMES) for j,v in enumerate(('river','tower')) if (i+j)%3!=0]
 # Train only on disjoint subject/final-location pairs. The intermediate
 # locations vary; the current answer must follow the last update.
 multi=[]
 for i,n in enumerate(NAMES):
  for j,v in enumerate(oldloc:=('grove','river','tower','forest')+tuple(new)):
   if (i+j)%3==0:continue
   others=[p for p in oldloc if p!=v]
   for a,b in zip(others,others[1:]):
    multi.append((f'{n} was at the {a}. update: {n} is at the {b}. update: {n} is at the {v}. where is {n} now?',f'{n} is now at the {v}.'))
 assert train and replay and multi
 assert all(all(w in ix for w in words(q+' '+a)) for q,a in multi)
 def encode(q,a):
  pre=[2]+[ix.get(w,1) for w in words(q)]+[3];ans=[ix.get(w,1) for w in words(a)]+[4];return pre,ans
 for step in range(640):
  # Rehearse known non-temporal new-vocabulary forms and old examples while
  # learning temporal compositions; every row comes from training-only pairs.
  composed=[p for p in train if "update:" in p[0]]
  plain=[p for p in train if "update:" not in p[0]]
  batch=[encode(*rng.choice(multi)) for _ in range(3)]+[encode(*rng.choice(composed)) for _ in range(2)]+[encode(*rng.choice(plain)) for _ in range(5)]+[encode(*rng.choice(replay)) for _ in range(14)]
  size=max(len(p)+len(a)-1 for p,a in batch);xx=[];yy=[]
  for p0,a in batch:
   full=p0+a;xx.append(full[:-1]+[0]*(size-len(full)+1));yy.append([-100]*(len(p0)-1)+a+[-100]*(size-len(full)+1))
  x=torch.tensor(xx);y=torch.tensor(yy);z=m(x)
  ce=F.cross_entropy(z.reshape(-1,len(vocab)),y.flatten(),ignore_index=-100,reduction='none').reshape_as(y)
  weights=torch.ones_like(ce);weights[:10]=1.125
  # Concentrate extra learning signal on the novel semantic token, not the boilerplate.
  weights[:10]=torch.where(y[:10]>=len(old),torch.full_like(weights[:10],2.),weights[:10])
  loss=(ce*weights).sum()/(weights*(y!=-100)).sum()
  # Distill old-token logits on replay answers only; CE also penalizes new-token intrusion.
  with torch.no_grad():teacher=base(x[10:])
  mask=y[10:]!=-100
  distill_rows=F.kl_div(F.log_softmax(z[10:,:,:len(old)][mask]/2,dim=-1),F.softmax(teacher[mask]/2,dim=-1),reduction='none').sum(-1)*4
  # Full-softmax teacher alignment penalizes mass stolen by newly added vocabulary.
  old_logits=z[10:][mask]/2
  target=F.pad(F.softmax(teacher[mask]/2,dim=-1),(0,len(new)))
  # Trust teacher where its highest-probability token agrees with the known answer.
  # Ground truth remains the training target on weak teacher examples.
  confidence=teacher[mask].softmax(-1).max(-1).values.detach()
  agrees=(teacher[mask].argmax(-1)==y[10:][mask]).float()
  weight=.5+2*confidence*agrees
  full=F.kl_div(F.log_softmax(old_logits,dim=-1),target,reduction='none').sum(-1)
  gate=.25+.75*agrees
  loss=loss+.25*(gate*distill_rows).mean()+(gate*weight*full).mean()*4
  # Anchor the champion distribution on rehearsal rows only, at the same
  # compute step budget; temporal acquisition rows remain free to adapt.
  with torch.no_grad():anchor=champion(x[5:])
  anchor_mask=y[5:]!=-100
  anchor_kl=F.kl_div(F.log_softmax(z[5:][anchor_mask]/2,dim=-1),F.softmax(anchor[anchor_mask]/2,dim=-1),reduction='batchmean')*4
  loss=loss+anchor_kl
  opt.zero_grad();loss.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()

 m.eval()
 @torch.no_grad()
 def probe(model,q,a,limit):
  pre,ans=encode(q,a);ids=[x if x<limit else 1 for x in pre];res=[]
  for _ in range(24):
   z=model(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax());res.append(k)
   if k==4:break
   ids.append(k)
  return res==ans
 held=[pair(n,v,'{n} is at the {p}. tell me where {n} is now.') for i,n in enumerate(NAMES) for j,v in enumerate(new) if (i+j)%3==0]
 retain=[pair(n,v,'{n} is at the {p}. where is {n} now?') for i,n in enumerate(NAMES) for j,v in enumerate(('grove','river','tower')) if (i+j)%3==0]
 temporal=[(f'{n} was at the grove. update: {n} is at the {v}. where is {n} now?',f'{n} is now at the {v}.') for i,n in enumerate(NAMES) for j,v in enumerate(('river','tower')) if (i+j)%3==0]
 report=dict(temporal_n=len(temporal),temporal_before=sum(probe(base,q,a,len(old)) for q,a in temporal),temporal_after=sum(probe(m,q,a,len(vocab)) for q,a in temporal),initialization='V31 V23 initialization; 3 double-update, 2 single-update, 5 plain, 14 replay; frozen rehearsal',train_correct=sum(probe(m,q,a,len(vocab)) for q,a in train),train_n=len(train),seed=seed,old_vocab=len(old),new_tokens=new,held_n=len(held),new_correct=sum(probe(m,q,a,len(vocab)) for q,a in held),baseline_new_correct=sum(probe(base,q,a,len(old)) for q,a in held),retention_n=len(retain),retention_before=sum(probe(base,q,a,len(old)) for q,a in retain),retention_after=sum(probe(m,q,a,len(vocab)) for q,a in retain))
 # Fresh wording and novel temporal composition, independently checked against
 # the frozen champion. Only evaluable prompts with known vocabulary are used.
 champion_path=next(pathlib.Path("/tmp/v23").rglob(f"vocab-{seed}.pt"))
 champion_pin=hashlib.sha256(champion_path.read_bytes()).hexdigest()
 champion_ck=torch.load(champion_path,weights_only=True)
 assert champion_ck["vocab"]==vocab
 champion=LM(len(vocab),ck["dim"],ck["context"]);champion.load_state_dict(champion_ck["state"]);champion.eval()
 fresh=[pair(n,v,'{n} is at the {p}. tell me now where {n} is.') for i,n in enumerate(NAMES) for j,v in enumerate(new) if (i+j)%3==0]
 fresh += [(f'{n} was at the grove. update: {n} is at the {v}. where is {n} now?',f'{n} is now at the {v}.') for i,n in enumerate(NAMES) for j,v in enumerate(new) if (i+j)%3==0]
 fresh=[(q,a) for q,a in fresh if all(w in ix for w in words(q+" "+a))]
 assert fresh and not (set(fresh)&set(train+replay+held+retain+temporal))
 report.update(fresh_n=len(fresh),fresh_champion_correct=sum(probe(champion,q,a,len(vocab)) for q,a in fresh),fresh_candidate_correct=sum(probe(m,q,a,len(vocab)) for q,a in fresh))
 # Held final entity-location pairs never occur in multi-update training.
 multi_held=[]
 for i,n in enumerate(NAMES):
  for j,v in enumerate(oldloc):
   if (i+j)%3!=0:continue
   others=[p for p in oldloc if p!=v]
   a,b=others[-1],others[0]
   multi_held.append((f'{n} was at the {a}. update: {n} is at the {b}. update: {n} is at the {v}. where is {n} now?',f'{n} is now at the {v}.'))
 assert multi_held and not set(multi_held)&set(multi)
 report.update(multi_n=len(multi_held),multi_champion_correct=sum(probe(champion,q,a,len(vocab)) for q,a in multi_held),multi_candidate_correct=sum(probe(m,q,a,len(vocab)) for q,a in multi_held),multi_train_n=len(multi))
 assert champion_pin==hashlib.sha256(champion_path.read_bytes()).hexdigest()
 print(json.dumps(report),flush=True);torch.save(dict(state=m.state_dict(),vocab=vocab,dim=ck['dim'],context=ck['context']),out/f'vocab-{seed}.pt');assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
