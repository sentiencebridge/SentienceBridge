"""Actual frozen neural recall checked against agent-local pre-action cargo observation."""
import json,secrets,collections,sys
from pathlib import Path
import torch
from semantic_recall_v17 import semantic
from authenticated_history_v13 import anchor
from receipt_domain_v43 import sign
from replay_v3 import replay
from train_entity_memory_v71 import Model
def main(root):
    torch.set_num_threads(2);key=secrets.token_bytes(32);groups=collections.defaultdict(list)
    for seed in range(31000,31016):
        histories={a:[(0,[0,i,2,2])] for i,a in enumerate(('A','B'))}
        for f in replay(seed)[1:]:
            o=f['observation'];out=f['outcome'];a=o['agent'];i=('A','B').index(a);h=histories[a]
            assert type(o['cargo']) is int and o['cargo'] in (0,1)
            expected=i if o['cargo'] else 2
            def validated(rows):
                head=anchor(rows);return semantic(key,a,seed,rows,head,sign(key,'eden-agent-'+a.lower(),seed,'fixture',head))
            normal=validated(h);assert normal is not None and normal[-1][3]==expected
            groups[len(normal)].append((normal,i,expected,False))
            # A correctly signed and semantically plausible extra transfer conflicts with current observation.
            alternative=h+[(len(h),[1,i,expected,2 if expected==i else i])]
            bad=validated(alternative);assert bad is not None and bad[-1][3]!=expected
            groups[len(bad)].append((bad,i,expected,True))
            if out['event']=='collect':h.append((len(h),[1,i,2,i]))
            elif out['event']=='deliver':h.append((len(h),[1,i,i,2]))
    for seed in (7101,7102):
        m=Model(True);m.load_state_dict(torch.load(next(Path(root).rglob(f'object_slots-{seed}.pt')),map_location='cpu',weights_only=True));m.eval()
        valid=accepted=conflict=withheld=0
        with torch.no_grad():
            for rows in groups.values():
                for start in range(0,len(rows),128):
                    chunk=rows[start:start+128];x,q,y,damaged=map(torch.tensor,zip(*chunk));matches=m(x,q).argmax(-1).eq(y)
                    valid+=int((~damaged).sum());accepted+=int((matches&~damaged).sum());conflict+=int(damaged.sum());withheld+=int((~matches&damaged).sum())
        print(json.dumps(dict(protocol='eden-observed-neural-v20',seed=seed,valid=valid,accepted=accepted,conflicting=conflict,withheld=withheld,authority=False,caveat='Actual local observation vs authenticated neural recall; a consistent observation does not prove history truth, host trusted, no action control.')),flush=True)
        assert valid==accepted and conflict==withheld
if __name__=='__main__':main(sys.argv[1])
