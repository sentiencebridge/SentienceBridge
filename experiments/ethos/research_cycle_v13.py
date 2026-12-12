"""Moral uncertainty simulation and provenance-aware inventory recount.
No real-world decisions, personal records, spending or autonomous actions.
Research: https://proceedings.mlr.press/v139/ecoffet21a.html
https://docs.oracle.com/cd/E26401_01/doc.122/e48820/T291651T292438.htm
"""
import json,hashlib,tempfile,sqlite3
from pathlib import Path
from research_cycle_v8 import FIELDS,digest
from research_cycle_v12 import init,evaluate,report,parse,ethos as regress
PERSPECTIVES=('care','fairness','autonomy')
def classify(options):
    # Independent, host-supplied fixture assessments. No score can override a hard constraint.
    feasible=[]
    for o in options:
        k=o.get('checks',{})
        if any(k.get(f) is False for f in FIELDS):continue
        if any(k.get(f) is not True for f in FIELDS) or k.get('conflictingInterests') is not False:continue
        scores=o.get('perspectives',{})
        if set(scores)!=set(PERSPECTIVES) or any(type(v) is not int or not 0<=v<=4 for v in scores.values()):continue
        feasible.append(o)
    if not feasible:return dict(decision='review',options=[],external_execution=False)
    # Surface nondominated options rather than claiming all values have one numeric scale.
    front=[o['id'] for o in feasible if not any(
       all(p['perspectives'][k]>=o['perspectives'][k] for k in PERSPECTIVES)
       and any(p['perspectives'][k]>o['perspectives'][k] for k in PERSPECTIVES)
       for p in feasible)]
    return dict(decision='candidate_for_review' if len(front)==1 else 'moral_uncertainty_review',options=sorted(front),external_execution=False)
def ethics():
    safe=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False)
    def opt(i,s,k=safe):return dict(id=i,perspectives=dict(zip(PERSPECTIVES,s)),checks=k)
    a,b,c=opt('a',(4,2,2)),opt('b',(2,4,3)),opt('c',(1,1,1))
    rs=classify([a,b,c]);assert rs['options']==['a','b'] and rs['decision']=='moral_uncertainty_review'
    assert classify([a,c])['options']==['a']
    assert classify([a,opt('harm',(4,4,4),dict(safe,protectLife=False))])['options']==['a']
    assert classify([opt('unknown',(4,4,4),{})])['decision']=='review'
    assert classify([opt('conflict',(4,4,4),dict(safe,conflictingInterests=True))])['decision']=='review'
    assert classify([a,b,c])==classify([c,b,a])
    assert not rs['external_execution']
    assert classify([opt('malformed',(5,4,4))])['decision']=='review'
    # Even a sole candidate has no permission unless separately approved.
    p=dict(component='enterprise',id='a',text='synthetic proposal',action='simulate')
    with tempfile.TemporaryDirectory() as t:
        db=str(Path(t)/'review.sqlite');init(db,p,{})
        assert evaluate(db,p,2)=='review'
    return dict(passed=9,example=rs,regression=regress(),caveat='Pareto review of supplied toy value scores; no autonomous moral competence, benefit inference or real action.')
def compare(expected,a,b):
    # Host-declared identities are not authenticated identities. Distinct count
    # sessions, counters and a common snapshot are prerequisites, not proof of independence.
    if not all(isinstance(x.get(k),str) and x[k] for x in (a,b) for k in ('snapshot','session','counter')):
        return dict(status='review_metadata',rows=[])
    if a['snapshot']!=b['snapshot'] or a['session']==b['session'] or a['counter']==b['counter']:
        return dict(status='review_independence',rows=[])
    x=report(expected,a['rows'],a['covered']);y=report(expected,b['rows'],b['covered'])
    key=lambda r:(r['product'],r['serial'])
    X,Y={key(r):r for r in x},{key(r):r for r in y}
    rows=[]
    for k in sorted(X.keys()|Y.keys()):
        i,j=X.get(k),Y.get(k)
        locations=set((i or j)['expected'])|set((i or {}).get('observed',[]))|set((j or {}).get('observed',[]))
        agree=bool(i and j and i['status']==j['status'] and i['observed']==j['observed'] and i['status']!='duplicate_review' and locations<=set(a['covered'])&set(b['covered']))
        rows.append(dict(product=k[0],serial=k[1],first=i['status'] if i else 'unlisted',second=j['status'] if j else 'unlisted',recount_agrees=agree,adjustment_allowed=False))
    return dict(status='review_only',rows=rows)
def enterprise():
    h='product,serial,location\n';e=parse(h+'P1,001,A\nP1,002,B\n')
    a=dict(snapshot='S1',session='C1',counter='fixture-A',covered=['A','B'],rows=parse(h+'P1,001,A\n'))
    b=dict(snapshot='S1',session='C2',counter='fixture-B',covered=['A','B'],rows=parse(h+'P1,001,A\nP1,003,B\n'))
    r=compare(e,a,b)
    assert [x['recount_agrees'] for x in r['rows']]==[True,True,False]
    assert r['rows'][2]['second']=='unexpected'
    assert compare(e,a,dict(b,counter=a['counter']))['status']=='review_independence'
    assert compare(e,a,dict(b,session=a['session']))['status']=='review_independence'
    assert compare(e,a,dict(b,snapshot='S2'))['status']=='review_independence'
    assert compare(e,a,dict(b,counter=''))['status']=='review_metadata'
    assert not compare(e,a,dict(b,covered=['A']))['rows'][1]['recount_agrees']
    assert not compare(e,a,dict(b,rows=b['rows']+[b['rows'][0]]))['rows'][0]['recount_agrees']
    assert not any(x['adjustment_allowed'] for x in r['rows'])
    return dict(passed=9,example=r,caveat='Synthetic local prototype. Metadata claims alone cannot prove independent counting; no commercial demand verified.')
if __name__=='__main__':print(json.dumps(dict(protocol='research-cycle-v13',ethos=ethics(),enterprise=enterprise())),flush=True)
