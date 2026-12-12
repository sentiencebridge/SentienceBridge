"""Evidence registry validity windows, synthetic host clock only."""
import json
from research_cycle_v20 import review as base_review,main as regress
from research_cycle_v16 import digest
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def review(proposals,records,registry,revision,now):
    deny=dict(status='review',candidates=[],external_execution=False)
    try:
        if type(now) is not int or type(revision) is not int or not isinstance(registry,dict):return deny
        if not isinstance(records,list) or len(records)>64:return deny
        for r in records:
            e=registry.get((r['reviewer'],r['sourceId']))
            if not isinstance(e,dict):return deny
            start,end=e.get('validFrom'),e.get('validUntil')
            if type(start) is not int or type(end) is not int or not start<=now<end or e.get('revoked') is not False:return deny
        return base_review(proposals,records,registry,revision)
    except (TypeError,KeyError,ValueError,AttributeError):return deny
def main():
    p=dict(id='a',text='synthetic welfare review',evidence=['fixture-1'],checks=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False),intervals={k:[2,3] for k in PERSPECTIVES})
    a=dict(id='a',digest=digest(p),revision=1,reviewer='fixture-A',sourceId='s1',facts='supported')
    b=dict(a,reviewer='fixture-B',sourceId='s2')
    k=('fixture-B','s2')
    reg={('fixture-A','s1'):dict(group='origin1',evidenceId='fixture-1',revision=1,validFrom=10,validUntil=20,revoked=False),k:dict(group='origin2',evidenceId='fixture-1',revision=1,validFrom=10,validUntil=20,revoked=False)}
    assert review([p],[a,b],reg,1,10)['status']=='candidate_for_review'
    assert review([p],[a,b],reg,1,9)['status']=='review'
    assert review([p],[a,b],reg,1,20)['status']=='review'
    assert review([p],[a,b],reg,1,True)['status']=='review'
    assert review([p],[a,b],dict(reg)|{k:dict(reg[k],revoked=True)},1,11)['status']=='review'
    assert review([p],[a,b],dict(reg)|{k:dict(reg[k],revoked=None)},1,11)['status']=='review'
    assert not review([p],[a,b],reg,1,11)['external_execution']
    regress()
    print(json.dumps(dict(protocol='ethos-v21-source-validity',passed=7,caveat='Host-provided clock and registry; no authentic external provenance or actual moral judgment. Review only.')),flush=True)
if __name__=='__main__':main()
