"""G9: balanced question-entity supervision from frozen G8; independent synthetic test split."""
import hashlib,json,pathlib,sys,random,torch
from torch.nn import functional as F
from generative_v147 import LM,words,NAMES,PLACES
from generative_v150 import data
# Frozen checkpoints; no training or selection on this test. Independently sampled locations.
def main(root,out):
 torch.set_num_threads(2);rng=random.Random(19001);rows=[]
 for i in range(192):
  n,m=rng.sample(NAMES,2);old,p,q=rng.sample(PLACES,3)
  context=f'{m} is at the {q}. {n} was at the {old}. update: {n} is at the {p}.'
  rows.append((context,n,p,m,q))
 results=[]
 for seed in (14701,14702):
  src=next(pathlib.Path(root).rglob(f'g9-{seed}.pt'));pin=hashlib.sha256(src.read_bytes()).hexdigest()
  ck=torch.load(src,weights_only=True);v=ck['vocab'];ix={w:i for i,w in enumerate(v)};m=LM(len(v),ck['dim'],ck['context']);m.load_state_dict(ck['state']);m.eval()
  @torch.no_grad()
  def gen(q):
   ids=[2]+[ix.get(w,1) for w in words(q)]+[3];out=[]
   for _ in range(24):
    logits=m(torch.tensor([ids[-64:]]))[0,-1].clone();logits[:4]=-float('inf');k=int(logits.argmax())
    if k==4:break
    ids.append(k);out.append(v[k])
   return ' '.join(out)
  a=b=both=0
  for c,n,p,k,q in rows:
   x=gen(f'{c} where is {n} now?')==' '.join(words(f'{n} is now at the {p}.'))
   y=gen(f'{c} where is {k} now?')==' '.join(words(f'{k} is now at the {q}.'))
   a+=x;b+=y;both+=x and y
  report=dict(seed=seed,n=len(rows),updated=a,other=b,both=both,authority=False,caveat='New randomly sampled location triples and reordered context; not a claim of zero semantic overlap with prior training.')
  print(json.dumps(report),flush=True);results.append(report);assert hashlib.sha256(src.read_bytes()).hexdigest()==pin
 pathlib.Path(out).mkdir(parents=True,exist_ok=True);pathlib.Path(out,'report.json').write_text(json.dumps(results))
if __name__=='__main__':main(*sys.argv[1:])
