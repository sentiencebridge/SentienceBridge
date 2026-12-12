"""Require registered reviews to cover every cited evidence item. Simulation only."""
import json
from research_cycle_v21 import review as prior, main as regress
from research_cycle_v16 import digest
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def review(proposals,records,registry,revision,now):
    deny=dict(status='review',candidates=[],external_execution=False)
    try:
        if not isinstance(proposals,list) or len(proposals)>32 or not isinstance(records,list) or len(records)>64:return deny
        by_id={p['id']:p for p in proposals}
        if len(by_id)!=len(proposals):return deny
        covered={k:set() for k in by_id}
        for r in records:
            e=registry[(r['reviewer'],r['sourceId'])]
            covered[r['id']].add(e['evidenceId'])
        for p in proposals:
            e=p['evidence']
            if not isinstance(e,list) or not e or len(e)>32 or any(not isinstance(x,str) or not x for x in e) or len(set(e))!=len(e):return deny
            if not set(e)<=covered[p['id']]:return dict(status='factual_uncertainty_review',candidates=[],external_execution=False)
        return prior(proposals,records,registry,revision,now)
    except (TypeError,KeyError,ValueError,AttributeError):return deny
def main():
    p=dict(id='a',text='synthetic welfare review',evidence=['e1','e2'],checks=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False),intervals={k:[2,3] for k in PERSPECTIVES})
    a=dict(id='a',digest=digest(p),revision=1,reviewer='fixture-A',sourceId='s1',facts='supported')
    b=dict(a,reviewer='fixture-B',sourceId='s2')
    k=('fixture-B','s2')
    reg={('fixture-A','s1'):dict(group='origin1',evidenceId='e1',revision=1,validFrom=10,validUntil=20,revoked=False),k:dict(group='origin2',evidenceId='e2',revision=1,validFrom=10,validUntil=20,revoked=False)}
    assert review([p],[a,b],reg,1,11)['status']=='candidate_for_review'
    assert review([p],[a,b],dict(reg)|{k:dict(reg[k],evidenceId='e1')},1,11)['status']=='factual_uncertainty_review'
    assert review([p],[a,b],reg,1,20)['status']=='review'
    assert review([dict(p,evidence=['e1','e1'])],[a,b],reg,1,11)['status']=='review'
    assert review([dict(p,evidence=[])],[a,b],reg,1,11)['status']=='review'
    assert review([p],[a,b],dict(reg)|{k:dict(reg[k],revoked=True)},1,11)['status']=='review'
    assert not review([p],[a,b],reg,1,11)['external_execution']
    regress()
    print(json.dumps(dict(protocol='ethos-v22-evidence-coverage',passed=7,caveat='All cited evidence IDs covered by host-registered reviews; not proof of accuracy, independence, sufficient evidence or moral competence. Two-reviewer fixture only. No execution.')),flush=True)
if __name__=='__main__':main()
