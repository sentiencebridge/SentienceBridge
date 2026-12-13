"""V2b: learned ordering with identical search coverage to balanced baseline.
Preserves V1 and V2 artifacts; new targets exclude all V2 train/test semantics.
"""
import collections,hashlib,importlib,json,math,pathlib,random,sys
v2=importlib.import_module('concept-selection-v2');v1=v2.v1
B=v2.B;P=v2.P;N=(B-2*P)//2
def order_schedule(mode):
 if mode=='balanced':s=[(i%2,P+i//2) for i in range(2*N)]
 else:
  first=int(mode=='concept')
  s=[(arm,i) for arm in (first,1-first) for i in range(P,P+N)]
 assert len(s)==2*N and set(s)=={(a,i) for a in (0,1) for i in range(P,P+N)}
 return s
SCHEDULES={m:order_schedule(m) for m in ('balanced','primitive','concept')}
def run(a,b,t,choose):
 pa,ha=v2.probe(a,t);pb,hb=v2.probe(b,t);x=v2.features(a,b,t,(pa,pb));target,fit,verify=t
 for cs,hits in ((a,ha),(b,hb)):
  for i,h in enumerate(hits):
   if h==len(fit):
    pred=cs[i][0]
    if all(pred[k]==target[k] for k in verify):return 2*P,pred==target,True
 for n,(arm,i) in enumerate(SCHEDULES[choose(x)],2*P+1):
  pred=(a,b)[arm][i][0]
  if all(pred[k]==target[k] for k in fit) and all(pred[k]==target[k] for k in verify):return n,pred==target,True
 return B,False,False
def fit_model(rows):
 d=len(rows[0][0]);mean=[sum(x[j] for x,y in rows)/len(rows) for j in range(d)]
 sd=[max(.01,(sum((x[j]-mean[j])**2 for x,y in rows)/len(rows))**.5) for j in range(d)]
 def norm(x):return [1.]+[(a-b)/s for a,b,s in zip(x,mean,sd)]
 weights=[[0.]*(d+1) for _ in range(2)]
 for epoch in range(150):
  for arm in range(2):
   grad=[0.]*(d+1)
   for x,y in rows:
    z=norm(x);err=sum(a*b for a,b in zip(weights[arm],z))-y[arm]
    for j,q in enumerate(z):grad[j]+=err*q
   for j in range(d+1):weights[arm][j]-=.08*(grad[j]/len(rows)+.02*weights[arm][j])
 def choose(x):
  z=norm(x);p=[sum(a*b for a,b in zip(w,z)) for w in weights]
  return 'balanced' if max(p)<.01 else ('primitive' if p[0]>p[1] else 'concept')
 return choose,dict(weights=weights,mean=mean,sd=sd,minimum_advantage=.01)
def fresh(seed,seen,family,n=32):
 r=random.Random(seed);rows=[]
 for _ in range(12000):
  if len(rows)==n:break
  op=lambda:r.choice(v1.OPS);motif=lambda:r.choice(v1.MOTIFS)
  if family=='suffix_recombination':p=motif()+motif()+(op(),op())
  elif family=='interleaved_extended':p=motif()+(op(),)+motif()+(op(),)
  elif family=='long_random':p=tuple(op() for _ in range(r.choice((7,8,9))))
  else:p=tuple(op() for _ in range(r.choice((4,5,6))))
  target=v1.table(p)
  if target in seen:continue
  seen.add(target);f=r.sample(range(125),8);v=r.sample([k for k in range(125) if k not in f],16);rows.append((target,f,v))
 assert len(rows)==n,(family,len(rows))
 return rows
def main():
 root,old,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
 src=root/'library.json';pin=hashlib.sha256(src.read_bytes()).hexdigest();reports=[]
 for g in json.loads(src.read_text())['groups']:
  seed=g['seed'];lib=[c['ops'] for c in g['concepts']]
  approved=json.loads((root/'approved.json').read_text())
  assert approved[str(seed)]==[dict(id=c['id'],digest=v1.digest(c)) for c in g['concepts']]
  a=list(v1.candidates([],seed+399));b=list(v1.candidates(lib,seed+399))
  seen={v1.table(x) for x in v1.traces(seed)}
  for i,f in enumerate(('recombination','random_control','interleaved','long_random')):v2.fixture(seed+2200+i,seen,f,32)
  train=v2.fixture(seed+2100,seen,'train_motif',96)+v2.fixture(seed+2101,seen,'random_control',96)
  rows=[]
  for t in train:
   base=v2.utility(run(a,b,t,lambda x:'balanced'))
   rows.append((v2.features(a,b,t),[v2.utility(run(a,b,t,lambda x,m=m:m))-base for m in ('primitive','concept')]))
  choose,model=fit_model(rows);(out/f'gate-{seed}.json').write_text(json.dumps(model))
  oldgate=json.loads((old/f'gate-{seed}.json').read_text())
  def old_select(x):
   z=[1.]+[(a-b)/s for a,b,s in zip(x,oldgate['mean'],oldgate['sd'])]
   p=1/(1+math.exp(-max(-30,min(30,sum(a*b for a,b in zip(z,oldgate['weights']))))))
   return 'concept' if p>.6 else 'primitive' if p<.4 else 'balanced'
  for i,f in enumerate(('suffix_recombination','random_control','interleaved_extended','long_random')):
   ts=fresh(seed+3300+i,seen,f);decisions=collections.Counter();res={m:[] for m in ('primitive','concept','balanced','v2_gate','v2b_gate','concept_first_same_coverage','primitive_first_same_coverage')}
   for t in ts:
    res['primitive'].append(v2.scan(a,range(B),*t));res['concept'].append(v2.scan(b,range(B),*t))
    res['v2_gate'].append(v2.adaptive(a,b,t,old_select))
    for m,policy in [('balanced',lambda x:'balanced'),('v2b_gate',choose),('concept_first_same_coverage',lambda x:'concept'),('primitive_first_same_coverage',lambda x:'primitive')]:res[m].append(run(a,b,t,policy))
    decisions[choose(v2.features(a,b,t))]+=1
   report=dict(seed=seed,family=f,decisions=dict(decisions),results={k:v2.summary(v) for k,v in res.items()},scope='fresh target tables exclude V2 train and test; identical candidate coverage for balanced and V2b; learned order, not improved representational capacity; fit-only features')
   print(json.dumps(report),flush=True);reports.append(report)
 assert hashlib.sha256(src.read_bytes()).hexdigest()==pin
 (out/'report.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
