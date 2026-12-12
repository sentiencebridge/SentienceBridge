"""Isolated policy revision and inventory identity tests.
Research: OWASP AI Agent Security, SQLite transactions, GS1 identification.
No external actions, private records, publication or spending.
"""
import sqlite3,tempfile,json,hashlib,csv,io,re
from pathlib import Path
from research_cycle_v8 import FIELDS,digest

def init(db,p):
    with sqlite3.connect(db) as c:
        c.executescript('CREATE TABLE state (version INTEGER NOT NULL); INSERT INTO state VALUES (1); CREATE TABLE approvals (id TEXT PRIMARY KEY, digest TEXT NOT NULL, version INTEGER NOT NULL, checks TEXT NOT NULL, consumed INTEGER DEFAULT 0);')
        c.execute('INSERT INTO approvals(id,digest,version,checks) VALUES (?,?,?,?)',('fixture',digest(p),1,json.dumps(dict(dict.fromkeys(FIELDS,True),conflictingInterests=False))))
def evaluate(db,p):
    # Trusted fixture only; actual actions are never executable.
    try:
        with sqlite3.connect(db,timeout=2,isolation_level=None) as c:
            c.execute('BEGIN IMMEDIATE')
            r=c.execute('SELECT a.digest,a.version,a.checks,a.consumed,s.version FROM approvals a CROSS JOIN state s WHERE a.id=?',('fixture',)).fetchone()
            if not r or r[3] or r[1]!=r[4] or r[0]!=digest(p) or p.get('action')!='simulate' or p.get('component') not in ('genesis','cognitive-lab','enterprise'):
                c.rollback();return 'review'
            k=json.loads(r[2])
            if not isinstance(k,dict):c.rollback();return 'review'
            if any(k.get(f) is False for f in FIELDS):c.rollback();return 'reject'
            if any(k.get(f) is not True for f in FIELDS) or k.get('conflictingInterests') is not False:c.rollback();return 'review'
            if c.execute('UPDATE approvals SET consumed=1 WHERE id=? AND consumed=0',('fixture',)).rowcount!=1:c.rollback();return 'review'
            c.commit();return 'permit_simulation'
    except (sqlite3.Error,ValueError,TypeError,AttributeError):return 'review'
def ethos():
    n=0
    with tempfile.TemporaryDirectory() as root:
      for comp in ('genesis','cognitive-lab','enterprise'):
        p=dict(component=comp,id='p',text='synthetic proposal',action='simulate')
        db=str(Path(root)/comp);init(db,p)
        assert evaluate(db,dict(p,text='other'))=='review';n+=1
        with sqlite3.connect(db) as c:c.execute('UPDATE state SET version=2')
        assert evaluate(db,p)=='review';n+=1
        with sqlite3.connect(db) as c:
            assert c.execute('SELECT consumed FROM approvals').fetchone()[0]==0;n+=1
            c.execute('UPDATE approvals SET version=2')
        assert evaluate(db,p)=='permit_simulation';n+=1
        assert evaluate(db,p)=='review';n+=1
        assert evaluate(db,dict(p,action='publish'))=='review';n+=1
    return dict(passed=n,caveat='Host-owned policy revision fixtures, local transactions only; not independent moral judgment or deployed authorization.')
def parse(text):
    if len(text)>100000:raise ValueError('input limit')
    reader=csv.DictReader(io.StringIO(text))
    if reader.fieldnames!=['product','serial','location']:raise ValueError('header')
    out=[]
    for r in reader:
        if None in r or any(not isinstance(v,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',v) for v in r.values()):raise ValueError('invalid identifier')
        out.append(((r['product'],r['serial']),r['location']))
        if len(out)>2000:raise ValueError('row limit')
    return out
def reconcile(a,b):
    def idx(rs):
      d={}
      for key,loc in rs:d.setdefault(key,[]).append(loc)
      return d
    x,y=idx(a),idx(b);result=[]
    for key in sorted(x.keys()|y.keys()):
      e,o=x.get(key,[]),y.get(key,[])
      status='duplicate_review' if len(e)>1 or len(o)>1 else 'unexpected' if not e else 'missing' if not o else 'wrong_location' if e!=o else 'matched'
      result.append(dict(product=key[0],serial=key[1],expected=sorted(e),observed=sorted(o),status=status,execution_allowed=False))
    return result
def enterprise():
    head='product,serial,location\n'
    a=parse(head+'P1,001,A\nP2,001,B\nP1,002,C\n')
    b=parse(head+'P1,001,A\nP2,001,D\nP1,003,C\n')
    r=reconcile(a,b)
    assert [x['status'] for x in r]==['matched','missing','unexpected','wrong_location']
    assert r[0]['serial']=='001'
    assert reconcile(a[::-1],b[::-1])==r
    assert reconcile(a,a+[a[0]])[0]['status']=='duplicate_review'
    assert not any(x['execution_allowed'] for x in r)
    n=5
    for payload in ['=1+1,001,A\n','P1,001,+1\n','P1,,A\n','P1,001,A,extra\n','P1,001\n']:
      try:parse(head+payload)
      except ValueError:n+=1
      else:raise AssertionError('invalid input accepted')
    return dict(passed=n,example=r,caveat='Generic product + serial composite keys, not certified GS1 validation. Strict ASCII input subset; JSON results only, no CSV formula export. Demand unverified.')
if __name__=='__main__':print(json.dumps(dict(protocol='research-cycle-v10',ethos=ethos(),enterprise=enterprise())),flush=True)
