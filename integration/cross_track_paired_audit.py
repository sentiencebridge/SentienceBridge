"""Read-only paired evaluation of pinned synthetic experiment artifacts.
Resample entire episodes/scenes, not individual correlated questions or stages.
No model training, no production access, no third-party Python dependencies.
"""
import json, math, random, sys, unittest
from collections import defaultdict
from pathlib import Path
from statistics import mean

def index(rows,key):
    result={}
    for row in rows:
        k=key(row)
        if k in result:raise ValueError(f'duplicate pair key: {k}')
        result[k]=row
    if not result:raise ValueError('empty input')
    return result

def paired(a,b,key,cluster,metric,verify=lambda a,b: True,seed=4611,n=5000):
    left=index(a,key);right=index(b,key)
    if left.keys()!=right.keys():raise ValueError('unmatched pair keys')
    groups=defaultdict(list)
    for k in sorted(left):
        x,y=left[k],right[k]
        if cluster(x)!=cluster(y) or not verify(x,y):raise ValueError('mismatched comparison')
        v=float(metric(y))-float(metric(x))
        if not math.isfinite(v):raise ValueError('nonfinite difference')
        groups[cluster(x)].append(v)
    units=[(sum(v),len(v)) for v in groups.values()]
    if len(units)<2:raise ValueError('need at least two independent clusters')
    point=sum(x for x,_ in units)/sum(k for _,k in units)
    rng=random.Random(seed);samples=[]
    for _ in range(n):
        sample=rng.choices(units,k=len(units))
        samples.append(sum(x for x,_ in sample)/sum(k for _,k in sample))
    samples.sort()
    return dict(pairs=len(left),clusters=len(units),delta=point,
        descriptive_interval95=[samples[int(.025*n)],samples[min(n-1,int(.975*n))]],
        improved=sum(sum(v)>0 for v in groups.values()),
        worsened=sum(sum(v)<0 for v in groups.values()),
        tied=sum(sum(v)==0 for v in groups.values()))

def load(root,name):
    matches=list(Path(root).rglob(name))
    if len(matches)!=1:raise ValueError(f'expected exactly one {name}, got {len(matches)}')
    return json.loads(matches[0].read_text())

def audit(cog,gen,rec):
    c=load(cog,'rows.json')
    results={}
    for condition in ('original','disjoint'):
        a=[r for r in c if r['condition']==condition and r['arm']=='independent']
        b=[r for r in c if r['condition']==condition and r['arm']=='augmented-fit']
        for field in ('brier','logLoss'):
            results['cognitive_'+condition+'_'+field]=paired(a,b,lambda r:r['episode'],lambda r:r['episode'],
                lambda r:r[field],lambda x,y:x['truth']==y['truth'])
    a=load(gen,'control_contrast_test_250.json')['records']
    b=load(gen,'contextual_contrast_test_250.json')['records']
    results['genesis_contrast_exact']=paired(a,b,lambda r:(r['scene'],r['expected']),lambda r:r['scene'],lambda r:r['exact'])
    def scene_all(rows):
        g=defaultdict(list)
        for r in rows:g[r['scene']].append(r['exact'])
        if any(len(v)!=2 for v in g.values()):raise ValueError('contrast scene not a pair')
        return [dict(scene=k,exact=all(v)) for k,v in g.items()]
    results['genesis_both_questions_correct']=paired(scene_all(a),scene_all(b),lambda r:r['scene'],lambda r:r['scene'],lambda r:r['exact'])
    for mode in ('neural','gated'):
        a=[r for r in load(rec,'frozen_trials.json') if r['mode']==mode]
        b=[r for r in load(rec,'trained_trials.json') if r['mode']==mode]
        for field in ('correct','utility','unsupported'):
            results['reciprocal_'+mode+'_'+field]=paired(a,b,lambda r:r['caseId'],lambda r:r['caseId'].rsplit('_',1)[0],lambda r:r[field])
    return dict(protocol='cross-track-paired-audit-v1',results=results,
       caveat='Descriptive paired cluster bootstrap on previously examined synthetic test sets; no population guarantee, no correction for multiple comparisons, no fresh test or architecture promotion. Positive delta means experimental minus reference, lower is better for losses and unsupported conclusions. Structural families may remain correlated across episodes.')

class Tests(unittest.TestCase):
    def test_constant(self):
        a=[dict(id=i,c=i//2,v=0) for i in range(8)]
        b=[dict(r,v=1) for r in a]
        r=paired(a,b,lambda x:x['id'],lambda x:x['c'],lambda x:x['v'],n=200)
        self.assertEqual(r['clusters'],4);self.assertEqual(r['pairs'],8)
        self.assertEqual(r['descriptive_interval95'],[1,1])
    def test_mismatch(self):
        with self.assertRaises(ValueError):paired([{'id':1}],[{'id':2}],lambda r:r['id'],lambda r:r['id'],lambda r:0)
    def test_duplicate(self):
        with self.assertRaises(ValueError):index([{'id':1},{'id':1}],lambda r:r['id'])
    def test_determinism(self):
        a=[dict(id=i,v=0) for i in range(8)];b=[dict(r,v=i%3-1) for i,r in enumerate(a)]
        args=(a,b,lambda x:x['id'],lambda x:x['id']//2,lambda x:x['v'])
        self.assertEqual(paired(*args,n=200),paired(*args,n=200))

if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:
        cog,gen,rec,out=sys.argv[1:]
        result=audit(cog,gen,rec)
        print(json.dumps(result),flush=True)
        Path(out).mkdir(parents=True,exist_ok=True)
        (Path(out)/'summary.json').write_text(json.dumps(result,indent=2))
