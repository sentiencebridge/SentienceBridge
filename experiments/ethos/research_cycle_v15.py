"""Separate factual and normative uncertainty; review only, no execution."""
import json
from research_cycle_v14 import assess,ethics,enterprise
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def review(options):
    if not isinstance(options,list) or len(options)>32:return dict(status='review',candidates=[],external_execution=False)
    ids=set()
    for o in options:
        if not isinstance(o,dict) or not isinstance(o.get('id'),str) or not o['id'] or o['id'] in ids:return dict(status='review',candidates=[],external_execution=False)
        ids.add(o['id'])
        # Explicit host assessment of decision-relevant factual support.
        if o.get('facts') not in ('supported','unresolved','contradicted'):return dict(status='review',candidates=[],external_execution=False)
    eligible=[o for o in options if o['facts']=='supported']
    result=assess(eligible)
    pending=[o['id'] for o in options if o['facts']=='unresolved']
    if pending:
        return dict(status='factual_uncertainty_review',candidates=result['candidates'],unresolved=sorted(pending),external_execution=False)
    return result
def main():
    safe=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False)
    def o(i,lo,hi,f='supported',checks=safe):return dict(id=i,facts=f,checks=checks,intervals={k:[lo,hi] for k in PERSPECTIVES})
    a,b,c=o('a',2,4),o('b',1,3),o('c',4,4,'unresolved')
    assert review([a,b])['status']=='moral_uncertainty_review'
    assert review([a,b,c])['status']=='factual_uncertainty_review'
    assert review([a,b,c])['candidates']==['a','b']
    assert review([a,o('h',4,4,checks=dict(safe,protectLife=False))])['candidates']==['a']
    assert review([a,o('x',4,4,'contradicted')])['candidates']==['a']
    assert review([a,dict(b,id='a')])['status']=='review'
    assert review([c])['candidates']==[]
    assert not review([a])['external_execution']
    print(json.dumps(dict(protocol='ethos-v15-facts-values',passed=8,regression=ethics(),enterprise_regression=enterprise(),caveat='Host-supplied factual status and moral intervals; no independent fact or morality inference. No authorization or external execution.')),flush=True)
if __name__=='__main__':main()
