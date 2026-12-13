"""Copy retained hash arrays into private immutable storage before accepting observations."""
import json
from observation_bound_v27 import Bound,digest
from replay_v3 import replay
class Frozen(Bound):
 def __init__(self,heads):super().__init__({k:tuple(v) for k,v in heads.items()})
def main():
 n=0
 for seed in range(39000,39016):
  frames=replay(seed)[1:];heads={'a':list(map(digest,frames))};s=Frozen(heads)
  for i,f in enumerate(frames,1):
   actor=f['observation']['agent'];bad=dict(f,unexpected=True);heads['a'][i-1]=digest(bad)
   assert not s.admit('a',bad,i,actor);assert s.admit('a',f,i,actor);n+=1
 print(json.dumps(dict(protocol='eden-observation-v29',valid=n,tampered_external_head_denied=n,authority=False,caveat='In-process defensive copy, not independent external custody.')))
if __name__=='__main__':main()
