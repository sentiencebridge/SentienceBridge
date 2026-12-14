"""Frozen V23 versus V29: previously unused wording and two-update sequences.
No training or checkpoint modification; existing training seeds, not new model seeds."""
import sys,torch,pathlib,hashlib,json,random
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES
torch.set_num_threads(2)
roots=list(map(pathlib.Path,sys.argv[1:]))
for seed in (11503,11504):
 models=[];pins=[]
 for root in roots:
  p=next(root.rglob(f'vocab-{seed}.pt'));pins.append((p,hashlib.sha256(p.read_bytes()).hexdigest()))
  ck=torch.load(p,weights_only=True);m=LM(len(ck['vocab']),ck['dim'],ck['context']);m.load_state_dict(ck['state']);m.eval();models.append(m)
  if len(models)==1:vocab=ck['vocab']
  else:assert vocab==ck['vocab']
 ix={w:i for i,w in enumerate(vocab)}
 old=['grove','river','tower','forest'];new=['orchard','harbor','meadow','canyon']
 @torch.no_grad()
 def probe(m,q,a):
  ids=[2]+[ix[w] for w in words(q)]+[3];out=[]
  for _ in range(24):
   z=m(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax());out.append(k)
   if k==4:break
   ids.append(k)
  return out==[ix[w] for w in words(a)]+[4]
 rng=random.Random(38100+seed)
 for family in ('new_wording','double_update','old_wording'):
  pairs=[]
  for n in NAMES:
   for loc in (old if family=='old_wording' else new):
    if family=='double_update':
     a,b=rng.sample([p for p in old+new if p!=loc],2)
     q=f'{n} was at the {a}. update: {n} is at the {b}. update: {n} is at the {loc}. where is {n} now?'
    else:q=f'tell me where {n} is. {n} is at the {loc}. where is {n} now?'
    ans=f'{n} is now at the {loc}.'
    if all(w in ix for w in words(q+' '+ans)):pairs.append((q,ans))
  assert len(pairs)==32 and len(set(pairs))==32
  print(json.dumps(dict(seed=seed,family=family,n=len(pairs),champion_correct=sum(probe(models[0],q,a) for q,a in pairs),candidate_correct=sum(probe(models[1],q,a) for q,a in pairs))),flush=True)
 assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in pins)
