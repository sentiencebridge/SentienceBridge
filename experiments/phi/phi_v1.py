"""PHI V1: bounded, synthetic paired experiments. Standard-library CPU only."""
import json, math, random, statistics, pathlib, sys
PHI=(1+math.sqrt(5))/2
SEEDS=(6101,6102,6103,6104)
BUDGETS=(8,16,32,64)
METHODS=('random','shifted_grid','sobol_1d','golden')
def sobol(i):
    # 1D Sobol: reverse bits of Gray code.
    g=i^(i>>1); x=0.; f=.5
    while g:
        if g&1:x+=f
        g>>=1; f*=.5
    return x
def points(method,n,r):
    shift=r.random()
    if method=='random':return [r.random() for _ in range(n)]
    if method=='shifted_grid':return [(shift+i/n)%1 for i in range(n)]
    if method=='sobol_1d':return [(shift+sobol(i))%1 for i in range(n)]
    if method=='golden':return [(shift+i/PHI)%1 for i in range(n)]
    raise ValueError(method)
def probability(family,a,b,c,u):
    if family=='smooth':return .5+.42*math.sin(2*math.pi*(b*u+a))
    if family=='threshold':return .12+.76*(u>a)
    if family=='curved':return .04+.92/(1+math.exp(-b*(u-a)))
    if family=='mixture':return .1+.4*(u>a)+.35*(u>b)+.1*math.sin(2*math.pi*(u+c))
    raise ValueError(family)
def truth(f,a,b,c):
    # Exact integral; no oracle model access during sampling.
    if f=='smooth':return .5+.42*(math.cos(2*math.pi*a)-math.cos(2*math.pi*(b+a)))/(2*math.pi*b)
    if f=='threshold':return .12+.76*(1-a)
    if f=='curved':return .04+.92*(math.log1p(math.exp(b*(1-a)))-math.log1p(math.exp(-b*a)))/b
    if f=='mixture':return .1+.4*(1-a)+.35*(1-b)
    raise ValueError(f)
def probability_audit(seed):
    rr=random.Random(seed); rows=[]
    for i in range(256):
        f=('smooth','threshold','curved','mixture')[i%4];a=rr.random();b=rr.uniform(.5,5) if f=='smooth' else rr.uniform(2,14) if f=='curved' else rr.random();c=rr.random()
        p=truth(f,a,b,c);y=int(rr.random()<p)
        rows.append((f,a,b,c,p,y))
    result=[]
    for n in BUDGETS:
        for method in METHODS:
            errors=[];bs=[];families={}
            for i,(f,a,b,c,p,y) in enumerate(rows):
                # Same shift for all methods; independent across cases.
                r=random.Random(seed*100000+n*1000+i)
                u=points(method,n,r); pred=statistics.fmean(probability(f,a,b,c,x) for x in u)
                assert 0<=pred<=1 and len(u)==n
                e=(pred-p)**2; errors.append(e);bs.append((pred-y)**2)
                families.setdefault(f,[]).append(e)
            result.append(dict(seed=seed,budget=n,method=method,n=len(rows),brier=statistics.fmean(bs),excess_expected_brier=statistics.fmean(errors),by_family={f:statistics.fmean(v) for f,v in families.items()}))
    return result
HISTORY=128
PROBES=12
def schedules():
    # Lag zero is the most recent record. All fixed schedules have 12 distinct lags.
    return {'recent':list(range(PROBES)),
            'uniform':[round(i*(HISTORY-1)/(PROBES-1)) for i in range(PROBES)],
            'geometric':[0,1,2,4,7,11,18,28,43,63,92,127],
            'fibonacci':[0,1,2,3,5,8,13,21,34,55,89,127]}
def memory_audit(seed):
    rr=random.Random(seed+20000); methods=list(schedules())+['random']; result=[]
    stats={(f,m):dict(n=0,exact=0,stale=0,abstain=0,missing_correct=0,present=0) for f in ('dense','sparse','burst','uniform_single') for m in methods}
    for i in range(1024):
        f=('dense','sparse','burst','uniform_single')[i%4]
        # Independently generated event streams; no Fibonacci preference in generator.
        p=rr.uniform(.12,.30) if f=='dense' else rr.uniform(.008,.035)
        center=rr.randrange(HISTORY);single=rr.randrange(HISTORY)
        hist=[(rr.randrange(1,9),rr.randrange(32)) for _ in range(HISTORY)]
        for lag in range(HISTORY):
            event=(rr.random()<p) if f in ('dense','sparse') else (abs(lag-center)<8 and rr.random()<.28) if f=='burst' else lag==single
            if event:hist[lag]=(0,rr.randrange(32))
        # 10% truly absent entity queries, balanced across families.
        if i%10==0:hist=[(1,v) if e==0 else (e,v) for e,v in hist]
        latest=next((j for j,(e,v) in enumerate(hist) if e==0),None)
        for m in methods:
            lags=random.Random(seed*100000+i).sample(range(HISTORY),PROBES) if m=='random' else schedules()[m]
            assert len(set(lags))==PROBES
            retrieved=next((j for j in sorted(lags) if hist[j][0]==0),None)
            d=stats[f,m];d['n']+=1;d['present']+=latest is not None
            if latest is None:d['missing_correct']+=retrieved is None
            elif retrieved==latest:d['exact']+=1
            elif retrieved is None:d['abstain']+=1
            else:d['stale']+=1
    for (f,m),d in stats.items():
        assert d['exact']+d['stale']+d['abstain']==d['present']
        result.append(dict(seed=seed,family=f,method=m,probes=PROBES,**d))
    return result
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    probability_rows=[r for seed in SEEDS for r in probability_audit(seed)]
    memory_rows=[r for seed in SEEDS for r in memory_audit(seed)]
    report={'protocol':'phi-v1','synthetic_only':True,'promotion':False,'authority':False,'persistent_ingestion':False,'probability':probability_rows,'memory':memory_rows}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    for n in BUDGETS:
        for m in METHODS:
            r=[x for x in probability_rows if x['budget']==n and x['method']==m]
            print(json.dumps(dict(protocol='phi-v1-probability',budget=n,method=m,n=sum(x['n'] for x in r),brier=statistics.fmean(x['brier'] for x in r),excess_expected_brier=statistics.fmean(x['excess_expected_brier'] for x in r),seed_excess=[x['excess_expected_brier'] for x in r])),flush=True)
    for m in list(schedules())+['random']:
        r=[x for x in memory_rows if x['method']==m]; totals={k:sum(x[k] for x in r) for k in ('n','present','exact','stale','abstain','missing_correct')}
        print(json.dumps(dict(protocol='phi-v1-memory',method=m,probes=PROBES,**totals,by_family={f:{k:sum(x[k] for x in r if x['family']==f) for k in ('present','exact','stale','abstain')} for f in ('dense','sparse','burst','uniform_single')})),flush=True)
if __name__=='__main__':main(pathlib.Path(sys.argv[1]))
