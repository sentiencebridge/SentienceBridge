"""Combine actual semantic authentication, retained-head guard, and frozen neural memory."""
import json,secrets,collections,sys
from pathlib import Path
import torch
from semantic_recall_v17 import semantic
from authenticated_history_v13 import anchor
from receipt_domain_v43 import sign
from replay_v3 import replay
from train_entity_memory_v71 import Model
def read(key,a,seed,rows,head,tag,retained):
    if head!=retained:return None
    return semantic(key,a,seed,rows,head,tag)
def main(root):
    torch.set_num_threads(2);key=secrets.token_bytes(32);groups=collections.defaultdict(list);valid=stale=0
    for seed in range(30000,30016):
        h={a:[(0,[0,i,2,2])] for i,a in enumerate(('A','B'))};previous={}
        for f in replay(seed)[1:]:
            out=f['outcome'];a=out['agent'];i=('A','B').index(a);rows=h[a]
            if out['event']=='collect':rows.append((len(rows),[1,i,2,i]))
            elif out['event']=='deliver':rows.append((len(rows),[1,i,i,2]))
            head=anchor(rows);tag=sign(key,'eden-agent-'+a.lower(),seed,'fixture',head)
            events=read(key,a,seed,rows,head,tag,head);assert events is not None
            if a in previous:
                old,prior,sig=previous[a]
                if prior!=head:
                    assert read(key,a,seed,old,prior,sig,head) is None;stale+=1
            previous[a]=(rows[:],head,tag)
            y=i if f['world']['cargo'][a] else 2;assert events[-1][3]==y
            groups[len(events)].append((events,i,y));valid+=1
    assert stale>0
    for seed in (7101,7102):
        m=Model(True);m.load_state_dict(torch.load(next(Path(root).rglob(f'object_slots-{seed}.pt')),map_location='cpu',weights_only=True));m.eval();correct=0
        with torch.no_grad():
            for rows in groups.values():
                for start in range(0,len(rows),128):
                    x,q,y=map(torch.tensor,zip(*rows[start:start+128]));correct+=int(m(x,q).argmax(-1).eq(y).sum())
        print(json.dumps(dict(protocol='eden-retained-neural-v19',seed=seed,correct=correct,total=valid,stale_rejected=stale,authority=False,caveat='Offline host retains current head; no independent witness or runtime authority.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
