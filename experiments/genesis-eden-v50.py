"""Genesis V50: independent decoder curriculum versus equal-update replay control.
Frozen V41 input; V49 integrated memory artifacts are not modified or promoted."""
import sys,pathlib,torch,random,json,hashlib
from torch.nn import functional as F
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES,PLACES,OBJECTS,COLORS,corpus
torch.set_num_threads(2)
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
for seed in (11503,11504):
 path=next(root.rglob(f'vocab-{seed}-balanced.pt'));pin=hashlib.sha256(path.read_bytes()).hexdigest()
 ck=torch.load(path,weights_only=True);vocab=ck['vocab'];ix={w:i for i,w in enumerate(vocab)}
 def eligible(row):return all(w in ix for w in words(' '.join(row))) and len(words(' '.join(row)))+3<=ck['context']
 rawtrain,rawtest,novel=corpus();known={q for q,a in rawtrain+rawtest+novel}
 replay=[r for r in rawtrain if eligible(r)]
 old=[r for r in rawtest+novel if eligible(r) and r not in set(rawtrain)]
 random.Random(5000).shuffle(old);old=old[:96]
 train=[];held=[];fresh=[]
 for i,n in enumerate(NAMES):
  for j,p in enumerate(PLACES):
   for k,o in enumerate(OBJECTS):
    c=COLORS[(i+j+k)%len(COLORS)];a=f'{n} found a {c} {o}.'
    rows=[(f'in the {p}, {n} found a {c} {o}. what did {n} find?',a),(f'{n} found a {c} {o} near the {p}. what did {n} find?',a),(f'{n} found a {c} {o} near the {p}. tell me what {n} found.',a),(f'near the {p}, {n} found a {c} {o}. tell me what {n} found.',a)]
    split=(i+2*j+3*k)%5==0
    for z,row in enumerate(rows):
     if eligible(row) and row[0] not in known:
      if z<2:(held if split else train).append(row)
      elif split:fresh.append(row)
 train=list(dict.fromkeys(train));held=list(dict.fromkeys(held));fresh=list(dict.fromkeys(fresh))
 assert train and held and fresh,(len(train),len(held),len(fresh))
 assert not {q for q,a in train}&{q for q,a in held+fresh}
 for rows in (held,fresh):random.Random(5001).shuffle(rows);del rows[96:]
 def make():
  m=LM(len(vocab),ck['dim'],ck['context']);m.load_state_dict(ck['state']);return m
 def encode(row):
  q,a=row;return [2]+[ix[w] for w in words(q)]+[3],[ix[w] for w in words(a)]+[4]
 def batch(rows):
  enc=[encode(r) for r in rows];size=max(len(p)+len(a)-1 for p,a in enc);xs=[];ys=[]
  for p,a in enc:
   z=p+a;pad=size-len(z)+1;xs.append(z[:-1]+[0]*pad);ys.append([-100]*(len(p)-1)+a+[-100]*pad)
  return torch.tensor(xs),torch.tensor(ys)
 @torch.no_grad()
 def evaluate(m,rows):
  m.eval();exact=0
  for row in rows:
   p,a=encode(row);g=[]
   for _ in range(24):
    z=m(torch.tensor([p[-ck['context']:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax());g.append(k)
    if k==4:break
    p.append(k)
   exact+=g==a
  return dict(exact=exact,n=len(rows))
 def audit(m):return {k:evaluate(m,v) for k,v in [('old',old),('held_composition',held),('held_surface',fresh)]}
 report=dict(protocol='genesis-v50-independent-curriculum',seed=seed,baseline=audit(make()),training_n=len(train),updates=120,promotion=False,checkpoint_sha256=pin,scope='single answer family, novel prompts versus V147 corpus; prior private memory and integrated checkpoints untouched')
 for mode in ('replay_control','curriculum'):
  torch.manual_seed(seed+5000);m=make();m.train();opt=torch.optim.AdamW(m.parameters(),lr=.0004);rr=random.Random(seed+5001);other=random.Random(seed+5002)
  for _ in range(120):
   rows=rr.choices(replay,k=16)+other.choices(train if mode=='curriculum' else replay,k=16)
   x,y=batch(rows);loss=F.cross_entropy(m(x).reshape(-1,len(vocab)),y.reshape(-1),ignore_index=-100);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  report[mode]=audit(m)
  if mode=='curriculum':torch.save(dict(state=m.state_dict(),vocab=vocab,dim=ck['dim'],context=ck['context'],parent=pin),out/f'curriculum-{seed}.pt')
 assert pin==hashlib.sha256(path.read_bytes()).hexdigest()
 print(json.dumps(report),flush=True)
