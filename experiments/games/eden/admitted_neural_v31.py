"""Interleave distinct retained worlds; neural histories are keyed by world and agent."""
import collections,json,sys
from pathlib import Path
import torch
from observation_freeze_v29 import Frozen
from observation_bound_v27 import digest
from replay_v3 import replay
from train_entity_memory_v71 import Model
def main(root):
 torch.set_num_threads(2);groups=collections.defaultdict(list);denied=0
 for seed in range(41000,41016,2):
  worlds={str(k):replay(k)[1:] for k in (seed,seed+1)};gate=Frozen({k:tuple(map(digest,v)) for k,v in worlds.items()});hist={(k,a):[[0,i,2,2]] for k in worlds for i,a in enumerate(('A','B'))}
  for j in range(max(map(len,worlds.values()))):
   for k,frames in worlds.items():
    if j>=len(frames):continue
    f=frames[j];o=f['observation'];a=o['agent'];i=('A','B').index(a);expected=i if o['cargo'] else 2
    other=next(v for x,v in worlds.items() if x!=k)
    if j<len(other) and digest(other[j])!=digest(f):assert not gate.admit(k,other[j],j+1,a);denied+=1
    assert gate.admit(k,f,j+1,a);h=hist[k,a];groups[len(h)].append((h[:],i,expected))
    if f['outcome']['event']=='collect':h.append([1,i,2,i])
    elif f['outcome']['event']=='deliver':h.append([1,i,i,2])
 for seed in (7101,7102):
  m=Model(True);m.load_state_dict(torch.load(next(Path(root).rglob(f'object_slots-{seed}.pt')),map_location='cpu',weights_only=True));m.eval();total=correct=0
  with torch.no_grad():
   for rows in groups.values():
    for start in range(0,len(rows),128):
     x,q,y=map(torch.tensor,zip(*rows[start:start+128]));correct+=int(m(x,q).argmax(-1).eq(y).sum());total+=len(y)
  print(json.dumps(dict(protocol='eden-admitted-neural-v31',seed=seed,total=total,correct=correct,cross_stream_denied=denied,authority=False)),flush=True);assert correct==total
if __name__=='__main__':main(sys.argv[1])
