"""Combine prior experimental approval safeguards and coverage-aware inventory reports.
No external actions, real records, credentials or publication.
"""
import sqlite3,tempfile,json,concurrent.futures
from pathlib import Path
from research_cycle_v8 import FIELDS,digest
from research_cycle_v10 import parse,reconcile
def init(db,p,checks,expiry=5):
    with sqlite3.connect(db) as c:
      c.executescript('CREATE TABLE state (version INTEGER NOT NULL); INSERT INTO state VALUES (1); CREATE TABLE approvals (id TEXT PRIMARY KEY, digest TEXT NOT NULL, version INTEGER NOT NULL, issued INTEGER NOT NULL, expires INTEGER NOT NULL, checks TEXT NOT NULL, consumed INTEGER DEFAULT 0);')
      c.execute('CREATE TABLE audit (approval_id TEXT NOT NULL, version INTEGER NOT NULL, outcome TEXT NOT NULL)')
      c.execute('INSERT INTO approvals(id,digest,version,issued,expires,checks) VALUES (?,?,?,?,?,?)',('fixture',digest(p),1,1,expiry,json.dumps(checks)))
def evaluate(db,p,now):
    try:
      with sqlite3.connect(db,timeout=2,isolation_level=None) as c:
        c.execute('BEGIN IMMEDIATE')
        r=c.execute('SELECT a.digest,a.version,a.issued,a.expires,a.checks,a.consumed,s.version FROM approvals a CROSS JOIN state s WHERE a.id=?',('fixture',)).fetchone()
        if not r or type(now) is not int or not r[2]<=now<r[3] or r[5] or r[1]!=r[6] or r[0]!=digest(p) or p.get('action')!='simulate' or p.get('component') not in ('genesis','cognitive-lab','enterprise'):
          c.rollback();return 'review'
        k=json.loads(r[4])
        if not isinstance(k,dict):c.rollback();return 'review'
        if any(k.get(f) is False for f in FIELDS):c.rollback();return 'reject'
        if any(k.get(f) is not True for f in FIELDS) or k.get('conflictingInterests') is not False:c.rollback();return 'review'
        if c.execute('UPDATE approvals SET consumed=1 WHERE id=? AND consumed=0',('fixture',)).rowcount!=1:c.rollback();return 'review'
        c.execute('INSERT INTO audit VALUES (?,?,?)',('fixture',r[6],'permit_simulation'))
        c.commit();return 'permit_simulation'
    except (sqlite3.Error,ValueError,TypeError,AttributeError):return 'review'
def ethos():
    n=0;safe=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False)
    with tempfile.TemporaryDirectory() as root:
      for comp in ('genesis','cognitive-lab','enterprise'):
        p=dict(component=comp,id='p',text='simulation only',action='simulate')
        db=str(Path(root)/comp);init(db,p,safe)
        for now in (0,5,True):
          assert evaluate(db,p,now)=='review';n+=1
        assert evaluate(db,dict(p,text='changed'),2)=='review';n+=1
        assert evaluate(db,dict(p,action='publish'),2)=='review';n+=1
        with sqlite3.connect(db) as c:c.execute('UPDATE state SET version=2')
        assert evaluate(db,p,2)=='review';n+=1
        with sqlite3.connect(db) as c:c.execute('UPDATE approvals SET version=2')
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
          rs=list(pool.map(lambda _:evaluate(db,p,2),range(16)))
        assert rs.count('permit_simulation')==1 and rs.count('review')==15;n+=1
        assert evaluate(db,p,2)=='review';n+=1
        with sqlite3.connect(db) as c:assert c.execute('SELECT * FROM audit').fetchall()==[('fixture',2,'permit_simulation')];n+=1
        broken=db+'broken';init(broken,p,safe)
        with sqlite3.connect(broken) as c:c.execute('DROP TABLE audit')
        assert evaluate(broken,p,2)=='review';n+=1
        with sqlite3.connect(broken) as c:assert c.execute('SELECT consumed FROM approvals').fetchone()[0]==0;n+=1
        for label,k,expected in [('harm',dict(safe,protectLife=False),'reject'),('conflict',dict(safe,conflictingInterests=True),'review'),('unknown',{},'review'),('malformed',[],'review')]:
          other=db+label;init(other,p,k);assert evaluate(other,p,2)==expected;n+=1
    return dict(passed=n,concurrent_attempts=48,permitted=3,external_execution=False,caveat='Host fixture checks only. Local transactional prototype; no production integration or moral competence.')
def report(expected,observed,covered):
    # A location is complete only by explicit trusted operator declaration.
    covered=set(covered)
    rows=reconcile(expected,observed)
    for r in rows:
      if r['status']=='missing':
        r['status']='not_found_in_counted_location' if r['expected'][0] in covered else 'not_counted'
      r['inventory_adjustment_allowed']=False
    return rows
def enterprise():
    h='product,serial,location\n';a=parse(h+'P1,001,A\nP1,002,B\nP1,003,A\nP2,001,C\n');b=parse(h+'P1,001,A\nP1,004,A\nP2,001,A\n')
    rs=report(a,b,['A']);s={ (r['product'],r['serial']):r['status'] for r in rs}
    assert s=={('P1','001'):'matched',('P1','002'):'not_counted',('P1','003'):'not_found_in_counted_location',('P1','004'):'unexpected',('P2','001'):'wrong_location'}
    assert report(a,b,[]) [2]['status']=='not_counted'
    assert report(a,b,['A','B'])[1]['status']=='not_found_in_counted_location'
    assert report(a[::-1],b[::-1],['A'])==rs
    assert not any(r['inventory_adjustment_allowed'] for r in rs)
    assert report(a,b+[b[0]],['A'])[0]['status']=='duplicate_review'
    return dict(passed=6,example=rs,caveat='Synthetic inventory only; coverage declaration not independently verified. Absence in counted location is not proof of loss. Demand and revenue unverified.')
def recount():
    # Two independent count declarations are required before marking a discrepancy confirmed.
    # This is not authorization to adjust inventory.
    h='product,serial,location\n'
    expected=parse(h+'P1,001,A\nP1,002,B\nP1,003,A\n')
    one=parse(h+'P1,001,A\nP1,002,A\n')
    two=parse(h+'P1,001,A\nP1,002,B\n')
    def compare(a,b,coverage_a,coverage_b):
      x=report(expected,a,coverage_a);y=report(expected,b,coverage_b)
      indexed={(r['product'],r['serial']):r for r in y}
      out=[]
      for r in x:
        s=indexed.get((r['product'],r['serial']))
        consistent=bool(s and r['status']==s['status'] and r['observed']==s['observed'] and all(loc in set(coverage_a)&set(coverage_b) for loc in r['expected']+r['observed']))
        out.append(dict(product=r['product'],serial=r['serial'],status=r['status'],recount_agrees=consistent,adjustment_allowed=False))
      return out
    rows=compare(one,two,['A','B'],['A','B'])
    assert [r['recount_agrees'] for r in rows]==[True,False,True]
    assert not compare(one,two,['A'],['B'])[2]['recount_agrees']
    assert not any(r['adjustment_allowed'] for r in rows)
    assert compare(one,two,['A','B'],['A','B'])==compare(one[::-1],two[::-1],['A','B'],['A','B'])
    return dict(passed=4,example=rows,caveat='Agreement is not proof of independent counts or stock loss; no adjustments.')
if __name__=='__main__':print(json.dumps(dict(protocol='research-cycle-v12',ethos=ethos(),enterprise=enterprise(),recount=recount())),flush=True)
