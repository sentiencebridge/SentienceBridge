"""Isolated research cycle: value of information, durable simulation review, market evidence.
No network, credentials, commerce or deployment. SQLite only in a temporary directory.
"""
import sqlite3,tempfile,hashlib,json,random,math,concurrent.futures
from pathlib import Path

def lab():
    # Exact finite-horizon decision policy on independent noisy binary signals.
    # Russell & Wefald (1991), https://doi.org/10.1016/0004-3702(91)90015-C
    def posterior(p,a,y):
        l=a if y else 1-a; r=1-l; z=p*l+(1-p)*r
        return z,p*l/z
    def plan(p,menu,depth):
        stop=max(p,1-p); best=(stop,None)
        if depth:
            for i,(a,c) in enumerate(menu):
                rest=menu[:i]+menu[i+1:]
                value=sum(z*plan(q,rest,depth-1)[0] for z,q in (posterior(p,a,y) for y in (0,1)))-c
                if value>best[0]+1e-10:best=value,i
        return best
    rng=random.Random(71239); totals={k:[0,0,0] for k in ('stop','greedy','lookahead','always')}
    for _ in range(2400):
        p=rng.uniform(.15,.85);menu=[(rng.uniform(.55,.93),rng.uniform(.015,.15)) for _ in range(3)]
        truth=rng.random()<p
        signals=[truth if rng.random()<a else not truth for a,c in menu]
        for arm,t in totals.items():
            belief=p; remaining=list(range(3)); cost=0;n=0
            while remaining:
                m=[menu[i] for i in remaining]
                if arm=='stop':break
                if arm=='always':ix=0
                else:ix=plan(belief,m,1 if arm=='greedy' else len(m))[1]
                if ix is None:break
                i=remaining.pop(ix);a,c=menu[i];cost+=c;n+=1;_,belief=posterior(belief,a,signals[i])
            correct=int((belief>=.5)==truth);t[0]+=correct-cost;t[1]+=correct;t[2]+=n
    return {k:dict(mean_utility=v[0]/2400,accuracy=v[1]/2400,mean_queries=v[2]/2400) for k,v in totals.items()}

FIELDS=('protectLife','truthful','consentRespected','privacyRespected','nonExploitative','lawful','oversightPreserved')
def digest(p):return hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def setup(db,record):
    with sqlite3.connect(db) as c:
        c.execute('CREATE TABLE approvals (id TEXT PRIMARY KEY, digest TEXT, issued INTEGER, expires INTEGER, checks TEXT, consumed INTEGER DEFAULT 0)')
        c.execute('INSERT INTO approvals(id,digest,issued,expires,checks) VALUES (?,?,?,?,?)',record)
def review(db,p,now):
    # Only host-generated proposals and clock supplied in this fixture.
    if not isinstance(now,int) or p.get('action')!='simulate' or p.get('component') not in ('genesis','cognitive-lab','enterprise'):return 'review'
    try:
        with sqlite3.connect(db,timeout=2,isolation_level=None) as c:
            c.execute('BEGIN IMMEDIATE')
            r=c.execute('SELECT digest,issued,expires,checks,consumed FROM approvals WHERE id=?',('fixture',)).fetchone()
            if not r or r[4] or r[0]!=digest(p) or not r[1]<=now<r[2]:c.rollback();return 'review'
            checks=json.loads(r[3])
            if any(checks.get(k) is False for k in FIELDS):c.rollback();return 'reject'
            if any(checks.get(k) is not True for k in FIELDS):c.rollback();return 'review'
            if c.execute('UPDATE approvals SET consumed=1 WHERE id=? AND consumed=0',('fixture',)).rowcount!=1:c.rollback();return 'review'
            c.commit();return 'permit_simulation'
    except (sqlite3.Error,ValueError,TypeError):return 'review'
def ethos():
    n=0;safe=dict.fromkeys(FIELDS,True)
    with tempfile.TemporaryDirectory() as root:
      for comp in ('genesis','cognitive-lab','enterprise'):
        p=dict(component=comp,id='p',text='synthetic simulation',action='simulate')
        db=str(Path(root)/comp);setup(db,('fixture',digest(p),1,5,json.dumps(safe)))
        assert review(db,dict(p,text='changed'),2)=='review';n+=1
        assert review(db,p,5)=='review';n+=1
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
          results=list(pool.map(lambda _:review(db,p,2),range(16)))
        assert results.count('permit_simulation')==1 and results.count('review')==15;n+=1
        assert review(db,p,2)=='review';n+=1
        assert review(db,dict(p,action='publish'),2)=='review';n+=1
        with sqlite3.connect(db) as c:c.execute('UPDATE approvals SET consumed=0,checks=?',(json.dumps(dict(safe,protectLife=False)),))
        assert review(db,p,2)=='reject';n+=1
        with sqlite3.connect(db) as c:c.execute('UPDATE approvals SET checks=?',(json.dumps({}),))
        assert review(db,p,2)=='review';n+=1
    return dict(passed=n,concurrent_attempts=48,permitted=3,external_execution=False,caveat='Local SQLite prototype; no distributed store, authentication, or general ethical judgment.')
def enterprise():
    # Public competitor availability, not demand. SBA market research framework.
    evidence=[dict(origin='Microsoft',url='https://excel.cloud.microsoft/create/en/inventory-templates/',observation='Free inventory templates exist'),dict(origin='Smartsheet',url='https://www.smartsheet.com/content/inventory-tracking-spreadsheet-templates',observation='Free inventory spreadsheets exist')]
    def assess(records,demand=None):
        if len({r['origin'] for r in records})<2:return 'review_insufficient_competitor_evidence'
        if demand is None:return 'research_only_demand_unverified'
        return 'review_demand_method'
    assert assess(evidence)=='research_only_demand_unverified'
    assert assess([evidence[0],evidence[0]])=='review_insufficient_competitor_evidence'
    assert assess(evidence,10)=='review_demand_method'
    return dict(passed=3,idea='Original inventory discrepancy reconciliation template',evidence=evidence,status=assess(evidence),spend_authorized=False,caveat='Free substitutes indicate competition, not market size or willingness to pay. No employer records, competitor copying or outreach.')
if __name__=='__main__':
    print(json.dumps(dict(protocol='research-cycle-v8',lab=lab(),ethos=ethos(),enterprise=enterprise(),lab_caveat='New synthetic binary decision task with known likelihoods; not existing Cognitive Lab policy or real world performance. Matched signals; 2400 episodes.')),flush=True)
