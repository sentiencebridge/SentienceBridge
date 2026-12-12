"""Bind independent factual review to exact evidence and proposal; review only.
NIST AI RMF and OWASP agent security. No authority or actions."""
import hashlib,json
from research_cycle_v15 import review,main as regression
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def assess(proposals,records,revision):
    fail=dict(status='review',candidates=[],external_execution=False)
    try:
        if type(revision) is not int or not isinstance(proposals,list) or not isinstance(records,list) or len(proposals)>32 or len(records)>32:return fail
        by_id={}
        for r in records:
            if r['id'] in by_id:return fail
            by_id[r['id']]=r
        out=[]
        for p in proposals:
            r=by_id.get(p['id'])
            # Host-held review is distinct from a proposal's own claims.
            facts='unresolved'
            if r and r['revision']==revision and r['digest']==digest(p) and r['reviewer']=='fixture-independent-reviewer' and r['facts'] in ('supported','contradicted'):
                facts=r['facts']
            out.append(dict(id=p['id'],facts=facts,checks=p['checks'],intervals=p['intervals']))
        return review(out)
    except (KeyError,TypeError,ValueError,AttributeError):return fail
def main():
    safe=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False)
    p=dict(id='a',text='synthetic care proposal',evidence=['fixture-1'],checks=safe,intervals={k:[2,3] for k in PERSPECTIVES})
    r=dict(id='a',digest=digest(p),revision=1,reviewer='fixture-independent-reviewer',facts='supported')
    assert assess([p],[r],1)['status']=='candidate_for_review'
    assert assess([dict(p,text='changed')],[r],1)['status']=='factual_uncertainty_review'
    assert assess([dict(p,evidence=['fixture-2'])],[r],1)['status']=='factual_uncertainty_review'
    assert assess([p],[r],2)['status']=='factual_uncertainty_review'
    assert assess([p],[dict(r,reviewer='self')],1)['status']=='factual_uncertainty_review'
    assert assess([p],[r,r],1)['status']=='review'
    assert assess([p],[],1)['candidates']==[]
    assert not assess([p],[r],1)['external_execution']
    harm=dict(p,checks=dict(safe,protectLife=False))
    assert assess([harm],[dict(r,digest=digest(harm))],1)['candidates']==[]
    regression()
    print(json.dumps(dict(protocol='ethos-v16-evidence-binding',passed=9,caveat='Host fixture records and identity label, not authenticated reviewers or independently established facts. No real action.')),flush=True)
if __name__=='__main__':main()
