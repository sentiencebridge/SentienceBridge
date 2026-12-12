"""Evidence independence and count review priorities, isolated synthetic fixtures."""
import json
from research_cycle_v17 import consensus,main as regress
from research_cycle_v16 import digest
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def independent(proposals,records,revision):
    deny=dict(status='review',candidates=[],external_execution=False)
    try:
        if not isinstance(records,list) or len(records)>64:return deny
        groups={}
        for r in records:
            g=r['sourceGroup']
            if not isinstance(g,str) or not g:return deny
            groups.setdefault(r['id'],[]).append(r)
        qualified=[]
        for rs in groups.values():
            if len(rs)==2 and rs[0]['sourceGroup']!=rs[1]['sourceGroup']:
                qualified.extend(rs)
        return consensus(proposals,qualified,revision)
    except (KeyError,TypeError,ValueError):return deny
def main():
    p=dict(id='a',text='synthetic welfare review',evidence=['fixture-1'],checks=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False),intervals={k:[2,3] for k in PERSPECTIVES})
    a=dict(id='a',digest=digest(p),revision=1,reviewer='fixture-A',sourceGroup='origin1',facts='supported')
    b=dict(a,reviewer='fixture-B',sourceGroup='origin2')
    assert independent([p],[a,b],1)['status']=='candidate_for_review'
    assert independent([p],[a,dict(b,sourceGroup='origin1')],1)['status']=='factual_uncertainty_review'
    assert independent([p],[a,dict(b,sourceGroup='')],1)['status']=='review'
    assert independent([p],[a,dict(b,facts='contradicted')],1)['status']=='factual_uncertainty_review'
    assert independent([p],[a,b],2)['status']=='factual_uncertainty_review'
    assert not independent([p],[a,b],1)['external_execution']
    regress()
    print(json.dumps(dict(protocol='ethos-v18-independent-source',passed=6,caveat='Host-declared source groups and reviews, not authenticated independence or autonomous ethics. No execution.')),flush=True)
if __name__=='__main__':main()
