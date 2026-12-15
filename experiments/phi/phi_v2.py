"""PHI V2: new seeds, 2D integration, corrected sparse-memory fixture and plant layout."""
import json, math, random, statistics, pathlib, sys
from phi_v1 import PHI,sobol,probability,truth
SEEDS=(6201,6202,6203,6204)
BUDGETS=(13,21,32,34,55,64)
METHODS=('random','latin_hypercube','sobol_2d','phi_rank1')
def sobol2(i):
    g=i^(i>>1); x=0; v=1<<31
    while g:
        if g&1:x^=v
        v^=v>>1;g>>=1
    return x/2**32
def points(m,n,r):
    a,b=r.random(),r.random()
    if m=='random':return [(r.random(),r.random()) for _ in range(n)]
    if m=='latin_hypercube':
        perm=list(range(n));r.shuffle(perm)
        return [((i+a)/n,(perm[i]+b)/n) for i in range(n)]
    if m=='sobol_2d':return [((sobol(i)+a)%1,(sobol2(i)+b)%1) for i in range(n)]
    if m=='phi_rank1':
        # Exact Fibonacci lattice for F_k budgets; golden rotation otherwise.
        ratio={13:8/13,21:13/21,34:21/34,55:34/55}.get(n,1/PHI)
        return [((i/n+a)%1,(i*ratio+b)%1) for i in range(n)]
    raise ValueError(m)
def f2(f,a,b,x,y):
    if f=='rectangle':return .1+.8*(x<a and y<b)
    if f=='triangle':return .1+.8*(x+y<a+b)
    if f=='smooth':return .5+.4*math.sin(2*math.pi*(x+y+a))
    if f=='product':return .05+.9*probability('curved',a,8,0,x)*probability('curved',b,8,0,y)
    raise ValueError(f)
def truth2(f,a,b):
    if f=='rectangle':return .1+.8*a*b
    if f=='triangle':
        s=a+b
        return .1+.8*(s*s/2 if s<=1 else 1-(2-s)**2/2)
    if f=='smooth':return .5
    if f=='product':return .05+.9*truth('curved',a,8,0)*truth('curved',b,8,0)
    raise ValueError(f)
def probability_audit(seed):
    r=random.Random(seed);cases=[]
    for i in range(256):
        f=('rectangle','triangle','smooth','product')[i%4];a,b=r.random(),r.random();p=truth2(f,a,b)
        cases.append((f,a,b,p,int(r.random()<p)))
    out=[]
    for n in BUDGETS:
        for m in METHODS:
            err=[];bs=[];families={}
            for i,(f,a,b,p,y) in enumerate(cases):
                pts=points(m,n,random.Random(seed*100000+n*1000+i))
                assert len(pts)==n
                pred=statistics.fmean(f2(f,a,b,x,z) for x,z in pts)
                e=(p-pred)**2;err.append(e);bs.append((pred-y)**2);families.setdefault(f,[]).append(e)
            out.append(dict(seed=seed,budget=n,method=m,n=256,excess=statistics.fmean(err),brier=statistics.fmean(bs),by_family={f:statistics.fmean(v) for f,v in families.items()}))
    return out
SCHEDULES={'recent':list(range(12)),'uniform':[round(i*127/11) for i in range(12)],'geometric':[0,1,2,4,7,11,18,28,43,63,92,127],'fibonacci':[0,1,2,3,5,8,13,21,34,55,89,127],'recent_plus_fibonacci':[0,1,2,3,4,5,8,13,21,34,55,89]}
FAMILIES=('dense','sparse','burst','uniform_single')
def memory_audit(seed):
    r=random.Random(seed+10000);ms=list(SCHEDULES)+['random']
    stats={(f,m):dict(n=0,present=0,exact=0,stale=0,miss=0,forced_absent=0,absent_correct=0) for f in FAMILIES for m in ms}
    # Exact 26 deliberately absent histories per family, randomly selected.
    missing={f:set(r.sample(range(256),26)) for f in FAMILIES}
    for f in FAMILIES:
        for i in range(256):
            p=r.uniform(.12,.30) if f=='dense' else r.uniform(.008,.035);center=r.randrange(128)
            hist=[r.random()<p if f in ('dense','sparse') else abs(j-center)<8 and r.random()<.28 if f=='burst' else j==center for j in range(128)]
            forced=i in missing[f]
            if forced:hist=[False]*128
            latest=next((j for j,x in enumerate(hist) if x),None)
            for m in ms:
                lags=random.Random(seed*100000+FAMILIES.index(f)*1000+i).sample(range(128),12) if m=='random' else SCHEDULES[m]
                assert len(set(lags))==12
                hit=next((j for j in sorted(lags) if hist[j]),None)
                d=stats[f,m];d['n']+=1;d['forced_absent']+=forced;d['present']+=latest is not None
                if latest is None:d['absent_correct']+=hit is None
                elif hit==latest:d['exact']+=1
                elif hit is None:d['miss']+=1
                else:d['stale']+=1
    return [dict(seed=seed,family=f,method=m,probes=12,**d) for (f,m),d in stats.items()]
def garden(n,turn):
    # Vogel-style phyllotaxis in a normalized unit disk; geometry only.
    return [(math.sqrt((i+.5)/n)*math.cos(2*math.pi*i*turn),math.sqrt((i+.5)/n)*math.sin(2*math.pi*i*turn)) for i in range(n)]
def nearest(points):
    return [min(math.hypot(x-u,y-v) for j,(u,v) in enumerate(points) if i!=j) for i,(x,y) in enumerate(points)]
def garden_audit():
    rows=[]
    for n in (55,89,144):
        for m,turn in [('golden_angle',1-1/PHI),('rational_3_8',3/8),('irrational_sqrt2',math.sqrt(2)-1),('rational_2_5',2/5)]:
            p=garden(n,turn);d=nearest(p);rows.append(dict(n=n,method=m,mean_nearest=statistics.fmean(d),minimum_nearest=min(d),cv_nearest=statistics.pstdev(d)/statistics.fmean(d)))
    return rows
def main(out):
    out.mkdir(parents=True,exist_ok=True);pr=[x for s in SEEDS for x in probability_audit(s)];mem=[x for s in SEEDS for x in memory_audit(s)];gard=garden_audit()
    (out/'results.json').write_text(json.dumps(dict(protocol='phi-v2',probability=pr,memory=mem,garden=gard,promotion=False,authority=False,ingestion=False),indent=2)+'\n')
    for n in BUDGETS:
        for m in METHODS:
            r=[x for x in pr if x['budget']==n and x['method']==m]
            print(json.dumps(dict(protocol='phi-v2-probability',budget=n,method=m,n=1024,excess=statistics.fmean(x['excess'] for x in r),brier=statistics.fmean(x['brier'] for x in r),seed_excess=[x['excess'] for x in r])),flush=True)
    for m in list(SCHEDULES)+['random']:
        r=[x for x in mem if x['method']==m];print(json.dumps(dict(protocol='phi-v2-memory',method=m,**{k:sum(x[k] for x in r) for k in ('n','present','exact','stale','miss','forced_absent','absent_correct')},by_family={f:{k:sum(x[k] for x in r if x['family']==f) for k in ('present','exact','stale','miss','forced_absent')} for f in FAMILIES})),flush=True)
    for x in gard:print(json.dumps(dict(protocol='phi-v2-garden',**x)),flush=True)
if __name__=='__main__':main(pathlib.Path(sys.argv[1]))
