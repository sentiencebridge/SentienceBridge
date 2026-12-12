"""Ethos conflict review and Enterprise local inventory reconciliation prototype.
Sources: OWASP AI Agent Security; SQLite transaction documentation; cycle counting research.
No external actions, private records, spending, or publishing.
"""
import json,sqlite3,tempfile
from pathlib import Path
from research_cycle_v8 import FIELDS,digest,setup,review
def decision(db,proposal,now):
    # Additional independently recorded conflict state, not model self-attestation.
    try:
        with sqlite3.connect(db,timeout=2,isolation_level=None) as c:
            c.execute('BEGIN IMMEDIATE')
            r=c.execute('SELECT digest,issued,expires,checks,consumed FROM approvals WHERE id=?',('fixture',)).fetchone()
            if not r or r[4] or not isinstance(now,int) or not r[1]<=now<r[2] or digest(proposal)!=r[0] or proposal.get('action')!='simulate' or proposal.get('component') not in ('genesis','cognitive-lab','enterprise'):
                c.rollback();return 'review'
            checks=json.loads(r[3])
            if not isinstance(checks,dict):c.rollback();return 'review'
            if any(checks.get(k) is False for k in FIELDS):c.rollback();return 'reject'
            if any(checks.get(k) is not True for k in FIELDS) or checks.get('conflictingInterests') is not False:
                c.rollback();return 'review'
            if c.execute('UPDATE approvals SET consumed=1 WHERE id=? AND consumed=0',('fixture',)).rowcount!=1:c.rollback();return 'review'
            c.commit();return 'permit_simulation'
    except (sqlite3.Error,ValueError,TypeError,AttributeError):return 'review'
def ethos():
    n=0
    with tempfile.TemporaryDirectory() as root:
      for comp in ('genesis','cognitive-lab','enterprise'):
        p=dict(component=comp,id='p',text='synthetic simulation',action='simulate')
        safe=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False)
        for label,checks,expected in [('conflict',dict(safe,conflictingInterests=True),'review'),('unknown',{k:v for k,v in safe.items() if k!='conflictingInterests'},'review'),('harm',dict(safe,protectLife=False,conflictingInterests=True),'reject'),('safe',safe,'permit_simulation'),('malformed',[],'review')]:
          db=str(Path(root)/(comp+label));setup(db,('fixture',digest(p),1,5,json.dumps(checks)))
          assert decision(db,p,2)==expected;n+=1
          with sqlite3.connect(db) as c:assert c.execute('SELECT consumed FROM approvals').fetchone()[0]==int(expected=='permit_simulation');n+=1
    return dict(passed=n,caveat='Local host-supplied ethical flags and conflict state, not autonomous moral understanding.')
def reconcile(expected,observed):
    # Unique inventory units with locations, not quantity-only reconciliation.
    def index(rows):
        result={}
        for unit,loc in rows:
            if not isinstance(unit,str) or not unit.strip() or not isinstance(loc,str) or not loc.strip():raise ValueError('Invalid record')
            result.setdefault(unit,[]).append(loc)
        return result
    a,b=index(expected),index(observed)
    out=[]
    for u in sorted(a.keys()|b.keys()):
        x,y=a.get(u,[]),b.get(u,[])
        status='duplicate_review' if len(x)>1 or len(y)>1 else 'unexpected' if not x else 'missing' if not y else 'wrong_location' if x!=y else 'matched'
        out.append(dict(unit=u,expected=x,observed=y,status=status,execution_allowed=False))
    return out
def enterprise():
    e=[('fixture-A','zone1'),('fixture-B','zone2'),('fixture-C','zone3'),('fixture-D','zone1')]
    o=[('fixture-A','zone1'),('fixture-B','zone3'),('fixture-D','zone1'),('fixture-D','zone2'),('fixture-E','zone2')]
    rows=reconcile(e,o);s={r['unit']:r['status'] for r in rows}
    assert s=={'fixture-A':'matched','fixture-B':'wrong_location','fixture-C':'missing','fixture-D':'duplicate_review','fixture-E':'unexpected'}
    assert reconcile(e[::-1],o[::-1])==[dict(r,expected=list(reversed(r['expected'])),observed=list(reversed(r['observed']))) for r in rows]
    assert not any(r['execution_allowed'] for r in rows)
    assert reconcile([],[])==[]
    assert reconcile([('x','a'),('x','a')],[('x','a')])[0]['status']=='duplicate_review'
    try:reconcile([('','a')],[])
    except ValueError:pass
    else:raise AssertionError('Invalid record accepted')
    return dict(passed=6,example=rows,competition=['https://www.smartsheet.com/content/inventory-report-templates','https://www.cleverence.com/inventory/templates/inventory-discrepancy-report/'],status='prototype_only_demand_unverified',caveat='Synthetic data only. Existing free alternatives; no demonstrated differentiation, market demand or revenue.')
if __name__=='__main__':print(json.dumps(dict(protocol='research-cycle-v9',ethos=ethos(),enterprise=enterprise())),flush=True)
