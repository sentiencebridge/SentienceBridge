"""Review source mapping from host registry, not proposal claims. Simulation only."""
import json
from research_cycle_v18 import independent
from research_cycle_v19 import main as regress
from research_cycle_v16 import digest
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def review(proposals,records,registry,revision):
    deny=dict(status='review',candidates=[],external_execution=False)
    try:
        if not isinstance(registry,dict) or not isinstance(records,list) or len(records)>64:return deny
        by_id={p['id']:p for p in proposals}
        if len(by_id)!=len(proposals):return deny
        bound=[]
        for r in records:
            key=(r['reviewer'],r['sourceId'])
            entry=registry.get(key)
            if not isinstance(entry,dict) or entry.get('evidenceId') not in by_id[r['id']]['evidence'] or entry.get('revision')!=revision:return deny
            group=entry.get('group')
            if not isinstance(group,str) or not group:return deny
            # Source grouping is supplied by host; ignore the reviewer's claim.
            bound.append(dict(r,sourceGroup=group))
        return independent(proposals,bound,revision)
    except (KeyError,TypeError,ValueError,AttributeError):return deny
def main():
    p=dict(id='a',text='synthetic welfare review',evidence=['fixture-1'],checks=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False),intervals={k:[2,3] for k in PERSPECTIVES})
    a=dict(id='a',digest=digest(p),revision=1,reviewer='fixture-A',sourceId='s1',sourceGroup='claimed1',facts='supported')
    b=dict(a,reviewer='fixture-B',sourceId='s2',sourceGroup='claimed2')
    registry={('fixture-A','s1'):dict(group='origin1',evidenceId='fixture-1',revision=1),('fixture-B','s2'):dict(group='origin2',evidenceId='fixture-1',revision=1)}
    assert review([p],[a,b],registry,1)['status']=='candidate_for_review'
    assert review([p],[a,b],dict(registry)|{('fixture-B','s2'):dict(registry[('fixture-B','s2')],group='origin1')},1)['status']=='factual_uncertainty_review'
    assert review([p],[a,dict(b,sourceId='unknown')],registry,1)['status']=='review'
    assert review([p],[a,b],registry,2)['status']=='review'
    assert not review([p],[a,b],registry,1)['external_execution']
    assert review([p],[a,b],dict(registry)|{('fixture-B','s2'):dict(registry[('fixture-B','s2')],evidenceId='unrelated')},1)['status']=='review'
    assert review([p,p],[a,b],registry,1)['status']=='review'
    regress()
    print(json.dumps(dict(protocol='ethos-v20-evidence-registry',passed=7,caveat='Registry is host fixture, not proof of real source independence or authenticated review. No execution.')),flush=True)
if __name__=='__main__':main()
