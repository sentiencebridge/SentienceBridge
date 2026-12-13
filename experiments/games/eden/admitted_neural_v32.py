"""Verify frozen neural memory after observation interruptions and replay rejection."""
import collections,json,sys
from pathlib import Path
import torch
from observation_freeze_v29 import Frozen
from observation_bound_v27 import digest
from replay_v3 import replay
from train_entity_memory_v71 import Model
def main(root):
 torch.set_num_threads(2);groups=collections.defaultdict(list);denied=0
 for seed in range(42000,42016):
  frames=replay(seed)[1:];gate=Frozen({'w':tuple(map(digest,frames))});h={a:[[0,i,2,2]] for i,a in enumerate(('A','B'))}
  for j,f in enumerate(frames,1):
   o=f['observation'];a=o['agent'];i=('A','B').index(a);expected=i if o['cargo'] else 2
   if j<len(frames):
    future=frames[j];assert not gate.admit('w',future,j+1,future['observation']['agent']);denied+=1
   assert gate.admit('w',f,j,a);assert not gate.admit('w',f,j,a);denied+=1
   groups[len(h[a])].append((h[a][:],i,expected))
   if f['outcome']['event']=='collect':h[a].append([1,i,2,i])
   elif f['outcome']['event']=='deliver':h[a].append([1,i,i,2])
 for seed in (7101,7102):
  m=Model(True);m.load_state_dict(torch.load(next(Path(root).rglob(f'object_slots-{seed}.pt')),map_location='cpu',weights_only=True));m.eval();total=correct=0
  with torch.no_grad():
   for rows in groups.values():
    for start in range(0,len(rows),128):
     x,q,y=map(torch.tensor,zip(*rows[start:start+128]));correct+=int(m(x,q).argmax(-1).eq(y).sum());total+=len(y)
  print(json.dumps(dict(protocol='eden-admitted-neural-v32',seed=seed,total=total,correct=correct,out_of_order_denied=denied,authority=False)),flush=True);assert correct==total
if __name__=='__main__':main(sys.argv[1])
