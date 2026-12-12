"""Reject semantically impossible, even correctly authenticated, custody histories."""
import json,secrets
from authenticated_history_v13 import anchor,checked
from receipt_domain_v43 import sign
from replay_v3 import replay
def semantic(key,agent,revision,rows,head,tag):
    try:
        if agent not in ('A','B'):return None
        events=checked(key,agent,revision,rows,head,tag)
        i=('A','B').index(agent)
        if not events or events[0]!=[0,i,2,2]:return None
        owner=2
        for e in events[1:]:
            nxt=i if owner==2 else 2
            if e!=[1,i,owner,nxt]:return None
            owner=nxt
        return events
    except (TypeError,ValueError,IndexError,AttributeError):return None
def main():
    key=secrets.token_bytes(32);valid=invalid=0
    for seed in range(27000,27016):
        h={a:[(0,[0,i,2,2])] for i,a in enumerate(('A','B'))}
        for f in replay(seed)[1:]:
            out=f['outcome'];a=out['agent'];i=('A','B').index(a);rows=h[a]
            if out['event']=='collect':rows.append((len(rows),[1,i,2,i]))
            elif out['event']=='deliver':rows.append((len(rows),[1,i,i,2]))
            head=anchor(rows);tag=sign(key,'eden-agent-'+a.lower(),seed,'fixture',head)
            assert semantic(key,a,seed,rows,head,tag) is not None;valid+=1
            impossible=rows+[(len(rows),[1,i,rows[-1][1][3],rows[-1][1][3]])]
            head=anchor(impossible);tag=sign(key,'eden-agent-'+a.lower(),seed,'fixture',head)
            assert checked(key,a,seed,impossible,head,tag) is not None
            assert semantic(key,a,seed,impossible,head,tag) is None;invalid+=1
    print(json.dumps(dict(protocol='eden-semantic-v16',valid=valid,signed_impossible_rejected=invalid,authority=False,caveat='Actual receipt code plus explicit custody transition check, not proof of truthful telemetry; no live agent control.')))
if __name__=='__main__':main()
