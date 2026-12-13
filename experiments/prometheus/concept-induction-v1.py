"""Prometheus V1: bounded symbolic concept induction and transfer.
No production, network, personal data, executable learned code, or autonomous authority.
Training traces are supplied successful programs, not independently learned solutions.
"""
import collections, hashlib, itertools, json, pathlib, random, sys

STATES=list(itertools.product(range(5),repeat=3))
INDEX={x:i for i,x in enumerate(STATES)}
OPS=('inc','scale','rotate','mix','reverse','shift')
MOTIFS=(('inc','mix','rotate'),('scale','shift','reverse'),('mix','inc','scale'))
SEEDS=(1337,2027,4099)
BUDGET=2400

def step(op,s):
 a,b,c=s
 if op=='inc':return ((a+1)%5,b,c)
 if op=='scale':return (a,(b*2)%5,c)
 if op=='rotate':return (b,c,a)
 if op=='mix':return (a,(a+b)%5,c)
 if op=='reverse':return (c,b,a)
 if op=='shift':return (a,b,(b+c+1)%5)
 raise ValueError('invalid primitive')
def table(program):
 out=[]
 for s in STATES:
  for op in program:s=step(op,s)
  out.append(INDEX[s])
 return tuple(out)
def digest(c):
 return hashlib.sha256(json.dumps(c,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def traces(seed):
 r=random.Random(seed)
 return [tuple([r.choice(OPS)]+list(r.choice(MOTIFS))+[r.choice(OPS)]) for _ in range(120)]
def discover(rows):
 counts=collections.Counter()
 # Count at most one occurrence per training task; no target/test tasks seen here.
 for row in rows:
  counts.update(set(row[i:i+k] for k in (2,3) for i in range(len(row)-k+1)))
 ranked=sorted(counts,key=lambda x:(-(counts[x]*(len(x)-1)-len(x)-1),-len(x),x))
 picked=[]
 for p in ranked:
  gain=counts[p]*(len(p)-1)-len(p)-1
  if gain<=0 or counts[p]<8:continue
  if table(p) in [table((op,)) for op in OPS] or any(table(p)==table(x['ops']) for x in picked):continue
  # Avoid a library filled by overlapping fragments of the same discovered pattern.
  if any(p==tuple(x['ops'][i:i+len(p)]) for x in picked for i in range(len(x['ops'])-len(p)+1)):continue
  item=dict(id='concept-'+str(len(picked)),ops=list(p),support=counts[p],estimated_savings=gain,table=list(table(p)))
  picked.append(item)
  if len(picked)==3:break
 return picked
def candidates(library,seed):
 # Equal candidate-test budgets, unit cost for a primitive or a macro invocation.
 # Fixed randomized tie ordering, with shared primitive order for each comparator.
 r=random.Random(seed);primitive=list(OPS);r.shuffle(primitive)
 vocab=[(o,) for o in primitive]+[tuple(x) for x in library]
 count=0
 for depth in range(1,8):
  for tokens in itertools.product(vocab,repeat=depth):
   if count>=BUDGET:return
   count+=1;expanded=sum(tokens,())
   yield table(expanded),len(expanded),depth
def tasks(seed,rows):
 r=random.Random(seed+199);train_semantics={table(x) for x in rows};seen=set()
 for family in ('recombination','random_control'):
  selected=[]
  for _ in range(3000):
   if len(selected)==32:break
   if family=='recombination':p=tuple(r.choice(MOTIFS))+tuple(r.choice(MOTIFS))
   else:p=tuple(r.choice(OPS) for _ in range(r.choice((4,5,6))))
   # Recombination has only nine bare motif pairs; vary a terminal primitive.
   if family=='recombination':p=p+(r.choice(OPS),)
   target=table(p)
   if target in train_semantics or target in seen:continue
   seen.add(target)
   fit=r.sample(range(len(STATES)),8)
   verify=r.sample([i for i in range(len(STATES)) if i not in fit],16)
   selected.append((target,fit,verify))
  assert len(selected)==32,(family,len(selected))
  yield family,selected
def solve(cands,target,fit,verify):
 for n,(pred,cost,tokens) in enumerate(cands,1):
  if all(pred[i]==target[i] for i in fit):
   # Independent evidence checks reject a wrong fit; continue bounded search.
   if all(pred[i]==target[i] for i in verify):
    return n,pred==target,cost,tokens,True
 return len(cands),False,0,0,False
def evaluate(bundle,approval):
 report=[]
 for group in bundle['groups']:
  seed=group['seed'];learned=group['concepts']
  assert approval[str(seed)]==[dict(id=x['id'],digest=digest(x)) for x in learned]
  rows=traces(seed);r=random.Random(seed+299)
  placebo=[]
  for c in learned:
   for attempt in range(1000):
    p=tuple(r.choice(OPS) for _ in c['ops'])
    if table(p) not in [table(x['ops']) for x in learned] and table(p) not in [table(x) for x in placebo] and table(p) not in [table((o,)) for o in OPS]:break
   else:raise RuntimeError('placebo generation exhausted')
   placebo.append(p)
  for family,examples in tasks(seed,rows):
   res={}
   for mode,lib in [('primitive',[]),('placebo',placebo),('learned',[c['ops'] for c in learned])]:
    cs=list(candidates(lib,seed+399))
    assert len(cs)==BUDGET
    outputs=[solve(cs,*t) for t in examples]
    res[mode]=dict(n=len(outputs),solved=sum(x[1] for x in outputs),accepted=sum(x[4] for x in outputs),false_accepted=sum(x[4] and not x[1] for x in outputs),candidate_tests=sum(x[0] for x in outputs),candidate_pool=len(cs),primitive_steps=sum(x[2] for x in outputs if x[1]),token_steps=sum(x[3] for x in outputs if x[1]))
   result=dict(seed=seed,family=family,concepts=[c['ops'] for c in learned],results=res)
   report.append(result);print(json.dumps(result),flush=True)
 return report
def main():
 mode,out=sys.argv[1:];out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 if mode=='discover':
  groups=[dict(seed=s,concepts=discover(traces(s))) for s in SEEDS]
  assert all(len(g['concepts'])==3 for g in groups)
  (out/'library.json').write_text(json.dumps(dict(groups=groups),indent=2))
 elif mode=='evaluate':
  b=json.loads((out/'library.json').read_text());a=json.loads((out/'approved.json').read_text())
  (out/'report.json').write_text(json.dumps(evaluate(b,a),indent=2))
 else:raise ValueError(mode)
if __name__=='__main__':main()
