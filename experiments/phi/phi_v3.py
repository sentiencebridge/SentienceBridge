"""PHI V3: learned recurrence coefficients and bounded unimodal search."""
import json, math, random, statistics, pathlib, sys
from fractions import Fraction
SEEDS=(6301,6302,6303,6304)
# Count unique objective evaluations. Terminal Fibonacci tie is perturbed.
def search(f,budget,method,rng):
    seen={}
    def get(x):
        if x not in seen:
            assert len(seen)<budget
            seen[x]=f(x)
        return seen[x]
    if method in ('grid','random'):
        for i in range(budget):get((i+.5)/budget if method=='grid' else rng.random())
    else:
        a,b=0.,1.;fib=[0,1]
        while len(fib)<=budget+2:fib.append(sum(fib[-2:]))
        k=budget+1;gold=(math.sqrt(5)-1)/2
        ratio=lambda k: fib[k-1]/fib[k] if method=='fibonacci' else gold
        x=b-(b-a)*ratio(k);y=a+(b-a)*ratio(k);fx,fy=get(x),get(y)
        while len(seen)<budget:
            k-=1
            if fx<=fy:
                b,y,fy=y,x,fx
                x=b-(b-a)*ratio(k)
                if x>=y-1e-14:x=max(a,y-1e-10)
                fx=get(x)
            else:
                a,x,fx=x,y,fy
                y=a+(b-a)*ratio(k)
                if y<=x+1e-14:y=min(b,x+1e-10)
                fy=get(y)
        assert a<=b
    x=min(seen,key=seen.get)
    return x,seen[x],len(seen)
def optimization(seed):
    rng=random.Random(seed);rows=[]
    for i in range(256):
        center=rng.uniform(.015,.985);power=rng.choice((1,2,3,4));left=rng.uniform(.5,3);right=rng.uniform(.5,3)
        f=lambda x:(left if x<center else right)*abs(x-center)**power
        for n in (8,13,21):
            for m in ('grid','random','golden','fibonacci'):
                x,y,c=search(f,n,m,random.Random(seed*1000+i));rows.append(dict(seed=seed,budget=n,method=m,error=abs(x-center),regret=y,calls=c))
    return rows
# Learn affine recurrence y=a*x_t+b*x_(t-1)+c by exact least squares from examples.
def fit(rows):
    a=[[sum(Fraction(x[i])*x[j] for x,y in rows) for j in range(3)]+[sum(Fraction(x[i])*y for x,y in rows)] for i in range(3)]
    for i in range(3):
        p=next(j for j in range(i,3) if a[j][i]);a[i],a[p]=a[p],a[i];a[i]=[v/a[i][i] for v in a[i]]
        for j in range(3):
            if i!=j:
                f=a[j][i];a[j]=[u-f*v for u,v in zip(a[j],a[i])]
    return [r[-1] for r in a]
def sequence(a,b,coef,n):
    z=[a,b]
    while len(z)<n:z.append(coef[0]*z[-1]+coef[1]*z[-2]+coef[2])
    return z
RULES={'fibonacci':(1,1,0),'arithmetic':(2,-1,0),'geometric':(2,0,0),'affine':(1,0,3)}
def recurrence(seed):
    rng=random.Random(seed);rows=[]
    for name,coef in RULES.items():
        train=[]
        for i in range(48):
            z=sequence(rng.randint(-9,9),rng.randint(-9,9),coef,6)
            train.extend(([z[j],z[j-1],1],z[j+1]) for j in range(1,5))
        learned=fit(train)
        # Compare a learned shared rule with constant last difference; no known coefficients in fit.
        for n in (8,16,32):
            for i in range(64):
                a,b=rng.randint(20,90),rng.randint(-90,-20);target=sequence(a,b,coef,n)
                for m,c in [('learned_affine',learned),('last_difference',(2,-1,0))]:
                    pred=sequence(a,b,c,n);rows.append(dict(seed=seed,family=name,length=n,method=m,exact=int(pred==target),endpoint=int(pred[-1]==target[-1])))
    return rows
def main(out):
    out.mkdir(parents=True,exist_ok=True);opt=[x for s in SEEDS for x in optimization(s)];rec=[x for s in SEEDS for x in recurrence(s)]
    report=[]
    for n in (8,13,21):
        for m in ('grid','random','golden','fibonacci'):
            r=[x for x in opt if x['budget']==n and x['method']==m];report.append(dict(protocol='phi-v3-search',budget=n,method=m,n=len(r),mean_error=statistics.fmean(x['error'] for x in r),mean_regret=statistics.fmean(x['regret'] for x in r),max_calls=max(x['calls'] for x in r)))
    for n in (8,16,32):
        for m in ('learned_affine','last_difference'):
            r=[x for x in rec if x['length']==n and x['method']==m];report.append(dict(protocol='phi-v3-recurrence',length=n,method=m,n=len(r),exact=sum(x['exact'] for x in r),endpoint=sum(x['endpoint'] for x in r)))
    for r in report:print(json.dumps(r),flush=True)
    (out/'results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main(pathlib.Path(sys.argv[1]))
