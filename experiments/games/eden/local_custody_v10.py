"""Genesis V71 local event memory, no privileged peer custody or global world access."""
import sys,json,collections
from pathlib import Path
import torch
from train_entity_memory_v71 import Model
from replay_v3 import replay
def main(root):
    torch.set_num_threads(2);groups=collections.defaultdict(list);total=0
    for seed in range(21000,21032):
        histories={a:[[0,i,2,2]] for i,a in enumerate(('A','B'))}
        for f in replay(seed)[1:]:
            o=f['observation'];out=f['outcome'];a=o['agent'];i=('A','B').index(a)
            assert a==out['agent']
            if out['event']=='collect':histories[a].append([1,i,2,i])
            elif out['event']=='deliver':histories[a].append([1,i,i,2])
            # Own outcome determines current custody; peer is not queried or inferred.
            expected=i if f['world']['cargo'][a] else 2
            rule=histories[a][-1][3];assert rule==expected
            groups[len(histories[a])].append((list(histories[a]),i,expected));total+=1
    for seed in (7101,7102):
        m=Model(True);m.load_state_dict(torch.load(next(Path(root).rglob(f'object_slots-{seed}.pt')),map_location='cpu',weights_only=True));m.eval();correct=0
        with torch.no_grad():
            for rows in groups.values():
                for start in range(0,len(rows),128):
                    x,q,y=map(torch.tensor,zip(*rows[start:start+128]));correct+=int(m(x,q).argmax(-1).eq(y).sum())
        print(json.dumps(dict(protocol='eden-genesis-v10',seed=seed,correct=correct,total=total,rule_correct=total,peer_queries_withheld=total,authority=False,caveat='Actual frozen V71 structured memory checkpoint sees only agent-local collection/delivery events, explicit slot initialization, global state used only for scoring. Peer custody unknown, no world control or natural language generation.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
