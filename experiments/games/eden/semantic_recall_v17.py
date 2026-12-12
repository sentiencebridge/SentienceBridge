"""Authenticated semantic history rejects numeric impostors (bool/float)."""
import json,secrets
from semantic_recall_v16 import semantic as base
from authenticated_history_v13 import anchor
from receipt_domain_v43 import sign
from replay_v3 import replay
def semantic(key,agent,revision,rows,head,tag):
    if type(rows) is not list or any(type(r) is not tuple or len(r)!=2 or type(r[0]) is not int or type(r[1]) is not list or len(r[1])!=4 or any(type(v) is not int for v in r[1]) for r in rows):return None
    return base(key,agent,revision,rows,head,tag)
def main():
    key=secrets.token_bytes(32);valid=invalid=0
    for seed in range(28000,28016):
        h={a:[(0,[0,i,2,2])] for i,a in enumerate(('A','B'))}
        for f in replay(seed)[1:]:
            out=f['outcome'];a=out['agent'];i=('A','B').index(a);rows=h[a]
            if out['event']=='collect':rows.append((len(rows),[1,i,2,i]))
            elif out['event']=='deliver':rows.append((len(rows),[1,i,i,2]))
            def check(r):
                head=anchor(r);return semantic(key,a,seed,r,head,sign(key,'eden-agent-'+a.lower(),seed,'fixture',head))
            assert check(rows) is not None;valid+=1
            for v in (False,0.0):
                bad=[(n,e[:]) for n,e in rows];bad[0][1][0]=v
                assert check(bad) is None;invalid+=1
    print(json.dumps(dict(protocol='eden-semantic-v17',valid=valid,signed_type_impostors_rejected=invalid,authority=False,caveat='Trusted-host typed fixture, no live authority or proof of telemetry truth.')))
if __name__=='__main__':main()
