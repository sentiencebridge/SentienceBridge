"""Frozen Genesis V71 research memory, offline Eden custody tracking.
Each agent has one abstract cargo slot; ownership is agent or depot (empty).
This is not tracking individual resource identity or natural language.
"""
import sys,json,collections
from pathlib import Path
import torch
from train_entity_memory_v71 import Model
from replay_v3 import replay
def examples():
    groups=collections.defaultdict(list);expected_count=0
    for seed in range(16000,16032):
        frames=replay(seed);events=[[0,0,2,2],[0,1,2,2]]
        for f in frames[1:]:
            out=f["outcome"];a=0 if out["agent"]=="A" else 1
            if out["event"]=="collect":events.append([1,a,2,a])
            elif out["event"]=="deliver":events.append([1,a,a,2])
            # Observer-only benchmark: query each agent's custody from recorded events.
            for slot,name in enumerate(("A","B")):
                expected=slot if f["world"]["cargo"][name] else 2
                baseline=next(e[3] for e in reversed(events) if e[1]==slot)
                assert baseline==expected
                groups[len(events)].append((list(events),slot,expected))
                expected_count+=1
    return groups,expected_count
def main(root):
    torch.set_num_threads(2);groups,total=examples();root=Path(root)
    for seed in (7101,7102):
        m=Model(True);m.load_state_dict(torch.load(next(root.rglob(f'object_slots-{seed}.pt')),map_location='cpu',weights_only=True));m.eval()
        correct=0;by_length={}
        with torch.no_grad():
            for length,rows in sorted(groups.items()):
                hit=0
                for start in range(0,len(rows),128):
                    chunk=rows[start:start+128];x,q,y=map(torch.tensor,zip(*chunk));hit+=int(m(x,q).argmax(-1).eq(y).sum())
                correct+=hit;by_length[str(length)]=[hit,len(rows)]
        print(json.dumps(dict(protocol='eden-genesis-v6',checkpoint_seed=seed,correct=correct,total=total,rule_correct=total,worlds=32,by_length=by_length,authority=False,caveat='Actual frozen V71 structured research memory; observer sees recorded actions, explicit abstract cargo slot mapping, repeated alternating custody, no language model or agent control.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
