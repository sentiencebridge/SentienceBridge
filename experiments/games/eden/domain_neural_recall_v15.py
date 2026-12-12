"""Test replay-domain isolation even when distinct worlds have identical custody histories.
Use the actual pinned Ethos and Genesis modules, not a substitute implementation.
"""
import json,sys,secrets,collections
from pathlib import Path
import torch
from train_entity_memory_v71 import Model
from replay_v3 import replay
from authenticated_history_v13 import anchor
from authenticated_neural_recall_v14 import read
from receipt_domain_v43 import sign
def main(root):
    torch.set_num_threads(2);key=secrets.token_bytes(32);groups=collections.defaultdict(list);valid=wrong_world=wrong_agent=wrong_world_identical=0
    for seed in range(26000,26016):
        h={a:[(0,[0,i,2,2])] for i,a in enumerate(('A','B'))}
        for f in replay(seed)[1:]:
            out=f['outcome'];a=out['agent'];i=('A','B').index(a);rows=h[a]
            if out['event']=='collect':rows.append((len(rows),[1,i,2,i]))
            elif out['event']=='deliver':rows.append((len(rows),[1,i,i,2]))
            head=anchor(rows);tag=sign(key,'eden-agent-'+a.lower(),seed,'fixture',head)
            events=read(key,a,seed,rows,head,tag,head);assert events is not None
            assert read(key,a,seed+1,rows,head,tag,head) is None;wrong_world+=1
            assert read(key,'B' if a=='A' else 'A',seed,rows,head,tag,head) is None;wrong_agent+=1
            if len(rows)==1:wrong_world_identical+=1
            expected=i if f['world']['cargo'][a] else 2;assert events[-1][3]==expected
            groups[len(events)].append((events,i,expected));valid+=1
    assert wrong_world_identical>0
    for seed in (7101,7102):
        m=Model(True);m.load_state_dict(torch.load(next(Path(root).rglob(f'object_slots-{seed}.pt')),map_location='cpu',weights_only=True));m.eval();correct=0
        with torch.no_grad():
            for rows in groups.values():
                for start in range(0,len(rows),128):
                    x,q,y=map(torch.tensor,zip(*rows[start:start+128]));correct+=int(m(x,q).argmax(-1).eq(y).sum())
        print(json.dumps(dict(protocol='eden-domain-recall-v15',seed=seed,total=valid,correct=correct,wrong_world_rejected=wrong_world,wrong_agent_rejected=wrong_agent,identical_initial_history_cases=wrong_world_identical,authority=False,caveat='Offline same-key domain binding against wrong world revision and agent; trusted retained head, no independent witness, no agent control.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
