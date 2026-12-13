"""G25: frozen G24 checkpoint audit. No training or private records."""
import hashlib, json, pathlib, random, sys
import torch
from generative_v147 import LM, words, NAMES, PLACES

torch.set_num_threads(2)
groups=[(n,m,a,b,c) for n in NAMES for m in NAMES if n!=m for a in PLACES for b in PLACES if a!=b for c in PLACES if c not in (a,b)]
random.Random(19001).shuffle(groups)
seen={g[:4] for g in groups[192:1500]}
# Exclude G22 training initial states and all its reported test tuples.
previous=set(groups[1884:2076])
fresh=[g for g in groups if g[:4] not in seen and g not in previous][192:384]
assert len(fresh)==192 and not ({g[:4] for g in fresh}&seen)
assert not set(fresh)&previous

def audit(root):
 for seed in (14701,14702):
  src=next(pathlib.Path(root).rglob(f'g24-{seed}.pt'))
  pin=hashlib.sha256(src.read_bytes()).hexdigest()
  ck=torch.load(src,weights_only=True,map_location='cpu')
  v=ck['vocab']; ix={s:i for i,s in enumerate(v)}
  model=LM(len(v),ck['dim'],ck['context']); model.load_state_dict(ck['state']); model.eval()
  @torch.no_grad()
  def gen(q):
   ids=[2]+[ix.get(w,1) for w in words(q)]+[3]; res=[]
   assert 1 not in ids, q
   for _ in range(24):
    z=model(torch.tensor([ids[-ck['context']:]]))[0,-1].clone()
    z[:4]=-float('inf'); k=int(z.argmax())
    if k==4: break
    ids.append(k); res.append(v[k])
   return ' '.join(res)
  for form in ('familiar','reordered'):
   first_ok=follow_ok=all_ok=0
   for n,m,a,b,c in fresh:
    first=f'{n} is at the {a}. {m} is at the {b}. where is {n} now?'
    prior=gen(first); ok=prior==' '.join(words(f'{n} is now at the {a}.'))
    update=f'now at the {c} is {n}.' if form=='familiar' else f'{n} is now at the {c}.'
    prefix=f'{first} {prior} {update}'
    follow=[gen(f'{prefix} where is {who} now?')==' '.join(words(f'{who} is now at the {loc}.')) for who,loc in ((n,c),(m,b))]
    first_ok+=ok; follow_ok+=sum(follow); all_ok+=ok and all(follow)
   print(json.dumps(dict(protocol='g25-frozen-audit',seed=seed,form=form,episodes=len(fresh),first_correct=first_ok,followups_correct=follow_ok,all_turns=all_ok,source_hash=pin,scope='disjoint from G22 dialogue initial states only; G23 first 192 tuples excluded; earlier training overlap not excluded')),flush=True)
  assert pin==hashlib.sha256(src.read_bytes()).hexdigest()

if __name__=='__main__': audit(sys.argv[1])
