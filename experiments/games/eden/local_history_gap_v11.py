"""Agent-local sequence completeness checks for neural custody memory.
Missing telemetry must not be mistaken for a complete experience history.
Host supplies monotonically increasing per-agent sequence numbers.
"""
import json,sys,collections
from pathlib import Path
import torch
from train_entity_memory_v71 import Model
from replay_v3 import replay
def prefix(rows):
    if not rows or any(type(n) is not int or n!=i for i,(n,_) in enumerate(rows)):return None
    return [e for _,e in rows]
def main(root):
    torch.set_num_threads(2);groups=collections.defaultdict(list);complete=gaps=denied=0
    for seed in range(22000,22032):
        histories={a:[(0,[0,i,2,2])] for i,a in enumerate(('A','B'))}
        for f in replay(seed)[1:]:
            o=f['observation'];out=f['outcome'];a=o['agent'];i=('A','B').index(a);h=histories[a]
            assert a==out['agent']
            if out['event']=='collect':h.append((len(h),[1,i,2,i]))
            elif out['event']=='deliver':h.append((len(h),[1,i,i,2]))
            expected=i if f['world']['cargo'][a] else 2
            events=prefix(h);assert events is not None and events[-1][3]==expected
            groups[len(events)].append((events,i,expected));complete+=1
            if len(h)>=3:
                # Drop a prior middle event while preserving host sequence identifiers.
                damaged=h[:1]+h[2:];gaps+=1;denied+=prefix(damaged) is None
    assert denied==gaps and gaps>0
    for seed in (7101,7102):
        m=Model(True);m.load_state_dict(torch.load(next(Path(root).rglob(f'object_slots-{seed}.pt')),map_location='cpu',weights_only=True));m.eval();correct=0
        with torch.no_grad():
            for rows in groups.values():
                for start in range(0,len(rows),128):
                    x,q,y=map(torch.tensor,zip(*rows[start:start+128]));correct+=int(m(x,q).argmax(-1).eq(y).sum())
        print(json.dumps(dict(protocol='eden-genesis-v11',seed=seed,correct=correct,total=complete,missing_middle_event_cases=gaps,withheld=denied,authority=False,caveat='Agent-local frozen Genesis V71 memory; deterministic sequence gate detects interior gaps, not a missing tail, forged sequence or incorrect telemetry. Offline only, no world control.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
