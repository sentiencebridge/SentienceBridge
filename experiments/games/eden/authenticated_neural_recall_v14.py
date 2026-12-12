"""Offline authenticated neural recall; retained head is a separate trusted input."""
import json,sys,secrets,collections
from pathlib import Path
import torch
from train_entity_memory_v71 import Model
from replay_v3 import replay
from authenticated_history_v13 import anchor,checked
from receipt_domain_v43 import sign
def read(key,agent,revision,rows,head,tag,retained):
    if head!=retained:return None
    return checked(key,agent,revision,rows,head,tag)
def main(root):
    torch.set_num_threads(2);key=secrets.token_bytes(32);groups=collections.defaultdict(list);valid=stale=denied=0
    for seed in range(25000,25016):
        h={a:[(0,[0,i,2,2])] for i,a in enumerate(('A','B'))};previous={}
        for f in replay(seed)[1:]:
            out=f['outcome'];a=out['agent'];i=('A','B').index(a);rows=h[a]
            if out['event']=='collect':rows.append((len(rows),[1,i,2,i]))
            elif out['event']=='deliver':rows.append((len(rows),[1,i,i,2]))
            head=anchor(rows);tag=sign(key,'eden-agent-'+a.lower(),seed,'fixture',head)
            # The trusted host retains the current head before handing the history to recall.
            retained=head;events=read(key,a,seed,rows,head,tag,retained);assert events is not None
            expected=i if f['world']['cargo'][a] else 2;assert events[-1][3]==expected
            groups[len(events)].append((events,i,expected));valid+=1
            if a in previous:
                old_rows,old_head,old_tag=previous[a]
                if old_head!=retained:
                    stale+=1;denied+=read(key,a,seed,old_rows,old_head,old_tag,retained) is None
            previous[a]=(list(rows),head,tag)
    assert stale>0 and stale==denied
    for seed in (7101,7102):
        m=Model(True);m.load_state_dict(torch.load(next(Path(root).rglob(f'object_slots-{seed}.pt')),map_location='cpu',weights_only=True));m.eval();correct=0
        with torch.no_grad():
            for rows in groups.values():
                for start in range(0,len(rows),128):
                    x,q,y=map(torch.tensor,zip(*rows[start:start+128]));correct+=int(m(x,q).argmax(-1).eq(y).sum())
        print(json.dumps(dict(protocol='eden-authenticated-neural-v14',seed=seed,correct=correct,total=valid,stale_receipts=stale,stale_rejected=denied,authority=False,caveat='Actual pinned Ethos and Genesis memory, offline trusted host retains current head; no defense against host compromise or joint rollback, no agent control.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
