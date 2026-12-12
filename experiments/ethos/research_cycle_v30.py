"""Stakeholder-aware moral review simulation; host assessments, no external execution."""
import json
from research_cycle_v29 import main as regress
from research_cycle_v15 import review as prior
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def review(options,groups):
    deny=dict(status='review',candidates=[],external_execution=False)
    if not isinstance(groups,list) or not groups or len(groups)>16 or any(not isinstance(g,str) or not g for g in groups) or len(set(groups))!=len(groups):return deny
    if not isinstance(options,list) or len(options)>32:return deny
    eligible=[];blocked=[];uncertain=[];seen=set()
    for o in options:
        if not isinstance(o,dict) or not isinstance(o.get('id'),str) or not o['id'] or o['id'] in seen:return deny
        seen.add(o['id']);imp=o.get('stakeholders')
        if not isinstance(imp,dict) or set(imp)!=set(groups):return deny
        if any(not isinstance(v,list) or len(v)!=2 or any(type(x) is not int for x in v) or not -2<=v[0]<=v[1]<=2 for v in imp.values()):return deny
        # Known severe harm cannot be traded off for aggregate benefit.
        if any(v[1]==-2 for v in imp.values()):blocked.append(o['id']);continue
        if any(v[0]==-2 for v in imp.values()):uncertain.append(o['id']);continue
        eligible.append(o)
    r=prior(eligible);r.update(blocked=sorted(blocked),stakeholder_uncertain=sorted(uncertain))
    if uncertain:r['status']='stakeholder_uncertainty_review'
    assert r['external_execution'] is False
    return r
def main():
    safe=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False);groups=['workers','customers','vulnerable_people']
    def opt(i,lo,hi,impact,**kw):return dict(id=i,facts='supported',checks=safe,intervals={k:[lo,hi] for k in PERSPECTIVES},stakeholders={g:impact if g=='vulnerable_people' else [1,2] for g in groups})|kw
    a=opt('safe',2,3,[0,1]);b=opt('harm',4,4,[-2,-2]);u=opt('uncertain',4,4,[-2,1])
    assert review([a,b],groups)['candidates']==['safe']
    assert review([a,b],groups)['blocked']==['harm']
    assert review([a,u],groups)['status']=='stakeholder_uncertainty_review'
    assert review([a,u],groups)['stakeholder_uncertain']==['uncertain']
    assert review([a,dict(b,stakeholders={})],groups)['status']=='review'
    assert review([a,opt('life',4,4,[2,2],checks=dict(safe,protectLife=False))],groups)['candidates']==['safe']
    assert review([a,b],groups)==review([b,a],groups)
    assert not review([a],groups)['external_execution']
    regress()
    print(json.dumps(dict(protocol='ethos-v30-stakeholder',passed=8,caveat='Ordinal host-supplied stakeholder effects, synthetic scenarios, conservative severe-harm floor, not autonomous ethical understanding. Separate review simulation, not deployed.')),flush=True)
if __name__=='__main__':main()
