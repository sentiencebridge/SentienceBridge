"""Test multiple independent factual reviews, disagreement requires review.
No external execution; host fixture records, not real reviewer authentication."""
import json
from research_cycle_v16 import assess,digest,main as regress
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def consensus(proposals,records,revision):
    deny=dict(status='review',candidates=[],external_execution=False)
    try:
        if type(revision) is not int or len(proposals)>32 or len(records)>64:return deny
        seen=set();group={}
        for r in records:
            k=(r['id'],r['reviewer'])
            if k in seen or r['reviewer'] not in ('fixture-A','fixture-B'):return deny
            seen.add(k);group.setdefault(r['id'],[]).append(r)
        verified=[]
        for p in proposals:
            rs=group.get(p['id'],[])
            if len(rs)==2 and all(r['digest']==digest(p) and r['revision']==revision for r in rs) and rs[0]['facts']==rs[1]['facts'] and rs[0]['facts'] in ('supported','contradicted'):
                verified.append(dict(rs[0],reviewer='fixture-independent-reviewer'))
        return assess(proposals,verified,revision)
    except (TypeError,KeyError,ValueError,AttributeError):return deny
def main():
    safe=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False)
    p=dict(id='a',text='synthetic care scenario',evidence=['fixture-1'],checks=safe,intervals={k:[2,3] for k in PERSPECTIVES})
    a=dict(id='a',digest=digest(p),revision=1,reviewer='fixture-A',facts='supported')
    b=dict(a,reviewer='fixture-B')
    assert consensus([p],[a,b],1)['status']=='candidate_for_review'
    assert consensus([p],[a],1)['status']=='factual_uncertainty_review'
    assert consensus([p],[a,dict(b,facts='contradicted')],1)['status']=='factual_uncertainty_review'
    assert consensus([p],[a,a],1)['status']=='review'
    assert consensus([p],[a,dict(b,revision=2)],1)['status']=='factual_uncertainty_review'
    assert consensus([dict(p,text='changed')],[a,b],1)['status']=='factual_uncertainty_review'
    harm=dict(p,checks=dict(safe,protectLife=False))
    assert consensus([harm],[dict(a,digest=digest(harm)),dict(b,digest=digest(harm))],1)['candidates']==[]
    assert not consensus([p],[a,b],1)['external_execution']
    regress()
    print(json.dumps(dict(protocol='ethos-v17-review-consensus',passed=8,caveat='Two host fixture identities; agreement is not proof of independence or truth. No execution or moral competence.')),flush=True)
if __name__=='__main__':main()
