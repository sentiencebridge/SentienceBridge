"""V2: learned per-instance search allocation; frozen V1 library.
All strategies have exactly 2400 candidate examinations available.
Probe examinations count toward the budget. No family labels or test truth in gate.
"""
import importlib,collections,hashlib,itertools,json,math,pathlib,random,sys
v1=importlib.import_module('concept-induction-v1')
B=2400; P=128
def fixture(seed,seen,family,n):
 rng=random.Random(seed);out=[]
 for _ in range(12000):
  if len(out)==n:break
  op=lambda:rng.choice(v1.OPS);motif=lambda:rng.choice(v1.MOTIFS)
  if family=='train_motif':p=(op(),)+motif()+motif()+(op(),)
  elif family=='recombination':p=motif()+motif()+(op(),)
  elif family=='interleaved':p=motif()+(op(),)+motif()
  elif family=='long_random':p=tuple(op() for _ in range(rng.choice((7,8,9))))
  else:p=tuple(op() for _ in range(rng.choice((4,5,6))))
  target=v1.table(p)
  if target in seen:continue
  seen.add(target);fit=rng.sample(range(125),8);verify=rng.sample([i for i in range(125) if i not in fit],16)
  out.append((target,fit,verify))
 assert len(out)==n,(family,len(out))
 return out
def scan(candidates,indices,target,fit,verify):
 tested=0
 for i in indices:
  pred,_,_=candidates[i];tested+=1
  if all(pred[k]==target[k] for k in fit) and all(pred[k]==target[k] for k in verify):
   return tested,pred==target,True
 return tested,False,False
def probe(cs,t):
 target,fit,verify=t
 hits=[sum(pred[k]==target[k] for k in fit) for pred,_,_ in cs[:P]]
 return [max(hits)/8,sum(hits)/(8*P),sum(h>=2 for h in hits)/P,sum(h>=4 for h in hits)/P],hits
def features(a,b,t,probes=None):
 # The gate sees only fit examples, not verification labels or latent task family.
 target,fit,_=t;stats=[]
 pairs=[(v1.STATES[i],v1.STATES[target[i]]) for i in fit]
 for j in range(3):
  stats.extend([sum(x[j]==y[j] for x,y in pairs)/8,len({y[j] for x,y in pairs})/5])
 aa,bb=(probe(a,t)[0],probe(b,t)[0]) if probes is None else probes
 return aa+bb+[x-y for x,y in zip(aa,bb)]+stats
def adaptive(a,b,t,policy):
 # Both probes are charged even if the first one solves. This deliberately
 # gives no free feature computation. Probe result is reused, not rescanned.
 pa,ha=probe(a,t);pb,hb=probe(b,t);x=features(a,b,t,(pa,pb));target,fit,verify=t
 # Reuse the measured fit counts rather than repeating candidate checks.
 for cs,hits in ((a,ha),(b,hb)):
  for i,h in enumerate(hits):
   if h==len(fit):
    pred=cs[i][0]
    if all(pred[k]==target[k] for k in verify):return 2*P,pred==target,True
 rem=B-2*P; order=policy(x)
 if order=='balanced':
  schedule=[(i%2,P+i//2) for i in range(rem)]
 else:
  primary=0 if order=='primitive' else 1
  first=1600
  schedule=[(primary,i) for i in range(P,P+first)]+[(1-primary,i) for i in range(P,P+rem-first)]
 for n,(arm,i) in enumerate(schedule,2*P+1):
  pred,_,_=(a,b)[arm][i]
  if all(pred[k]==target[k] for k in fit) and all(pred[k]==target[k] for k in verify):return n,pred==target,True
 return B,False,False
def utility(r):return float(r[1])-.15*r[0]/B-2*float(r[2] and not r[1])
def train(rows):
 # Weighted logistic classifier predicts relative realized utility of
 # concept-first versus primitive-first schedules, with balanced fallback.
 d=len(rows[0][0]);mean=[sum(x[j] for x,y,w in rows)/len(rows) for j in range(d)]
 sd=[max(.01,(sum((x[j]-mean[j])**2 for x,y,w in rows)/len(rows))**.5) for j in range(d)]
 weights=[0.]*(d+1)
 def norm(x):return [1.]+[(a-b)/s for a,b,s in zip(x,mean,sd)]
 def prob(x):return 1/(1+math.exp(-max(-30,min(30,sum(w*z for w,z in zip(weights,norm(x)))))))
 for epoch in range(180):
  grad=[0.]*(d+1)
  for x,y,w in rows:
   err=(prob(x)-y)*w
   for j,z in enumerate(norm(x)):grad[j]+=err*z
  for j in range(d+1):weights[j]-=.15*(grad[j]/len(rows)+.01*weights[j])
 return prob,dict(weights=weights,mean=mean,sd=sd)
def summary(results):
 return dict(n=len(results),solved=sum(r[1] for r in results),accepted=sum(r[2] for r in results),false_accepted=sum(r[2] and not r[1] for r in results),candidate_tests=sum(r[0] for r in results))
def main():
 root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
 source=root/'library.json';pin=hashlib.sha256(source.read_bytes()).hexdigest()
 bundle=json.loads(source.read_text());approved=json.loads((root/'approved.json').read_text());reports=[]
 for g in bundle['groups']:
  seed=g['seed'];lib=[c['ops'] for c in g['concepts']]
  assert approved[str(seed)]==[dict(id=c['id'],digest=v1.digest(c)) for c in g['concepts']]
  a=list(v1.candidates([],seed+399));b=list(v1.candidates(lib,seed+399));assert len(a)==len(b)==B
  seen={v1.table(x) for x in v1.traces(seed)}
  # Reserve evaluation tasks before constructing selector training set.
  test={f:fixture(seed+2200+i,seen,f,32) for i,f in enumerate(('recombination','random_control','interleaved','long_random'))}
  examples=fixture(seed+2100,seen,'train_motif',96)+fixture(seed+2101,seen,'random_control',96)
  rows=[]
  for t in examples:
   p=adaptive(a,b,t,lambda x:'primitive');l=adaptive(a,b,t,lambda x:'concept')
   delta=utility(l)-utility(p)
   if abs(delta)>1e-9:rows.append((features(a,b,t),float(delta>0),abs(delta)))
  assert rows
  predict,model=train(rows)
  (out/f'gate-{seed}.json').write_text(json.dumps(model,indent=2))
  def select(x):
   q=predict(x)
   return 'concept' if q>.6 else 'primitive' if q<.4 else 'balanced'
  for family,ts in test.items():
   res={m:[] for m in ('primitive','concept','fixed_balanced','primitive_first','concept_first','learned_gate','oracle')}
   decisions=collections.Counter()
   for t in ts:
    for m,cs in [('primitive',a),('concept',b)]:res[m].append(scan(cs,range(B),*t))
    for m,policy in [('fixed_balanced',lambda x:'balanced'),('primitive_first',lambda x:'primitive'),('concept_first',lambda x:'concept'),('learned_gate',select)]:
     res[m].append(adaptive(a,b,t,policy))
    decisions[select(features(a,b,t))]+=1
    res['oracle'].append(max((res[m][-1] for m in ('fixed_balanced','primitive_first','concept_first')),key=utility))
   report=dict(seed=seed,family=family,training_n=len(examples),informative_training_n=len(rows),decisions=dict(decisions),results={k:summary(v) for k,v in res.items()},scope='disjoint finite-domain target tables; OOD interleaved motifs and longer random programs; gate sees fit examples only; probe budget charged; oracle uses test outcomes solely for upper bound')
   print(json.dumps(report),flush=True);reports.append(report)
 assert pin==hashlib.sha256(source.read_bytes()).hexdigest()
 (out/'report.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
