"""Authenticated local custody history fixture using actual pinned Ethos receipt code."""
import hashlib,json,secrets
from replay_v3 import replay
from receipt_domain_v43 import sign,verify
from local_history_count_v12 import prefix
def anchor(rows):
    return len(rows),hashlib.sha256(json.dumps(rows,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def checked(key,agent,revision,rows,expected,tag):
    events=prefix(rows,expected[0])
    if events is None or anchor(rows)!=expected:return None
    if not verify(key,'eden-agent-'+agent.lower(),revision,'fixture',expected,tag,expected):return None
    return events
def main():
    key=secrets.token_bytes(32);valid=altered=truncated=wrong_agent=0
    for seed in range(24000,24032):
        h={a:[(0,[0,i,2,2])] for i,a in enumerate(('A','B'))}
        for f in replay(seed)[1:]:
            out=f['outcome'];a=out['agent'];i=('A','B').index(a);rows=h[a]
            if out['event']=='collect':rows.append((len(rows),[1,i,2,i]))
            elif out['event']=='deliver':rows.append((len(rows),[1,i,i,2]))
            head=anchor(rows);tag=sign(key,'eden-agent-'+a.lower(),seed,'fixture',head)
            events=checked(key,a,seed,rows,head,tag);assert events is not None and events[-1][3]==(i if f['world']['cargo'][a] else 2);valid+=1
            changed=[(n,e[:]) for n,e in rows];changed[-1][1][3]=(changed[-1][1][3]+1)%3
            assert checked(key,a,seed,changed,head,tag) is None;altered+=1
            assert checked(key,a,seed,rows[:-1],head,tag) is None;truncated+=1
            assert checked(key,'B' if a=='A' else 'A',seed,rows,head,tag) is None;wrong_agent+=1
    print(json.dumps(dict(protocol='eden-ethos-v13',valid=valid,altered_rejected=altered,truncated_rejected=truncated,cross_agent_rejected=wrong_agent,authority=False,caveat='Actual Ethos V43 receipt code; trusted host generates expected head and ephemeral key, no protection against compromised host, no live action authority.')))
if __name__=='__main__':main()
