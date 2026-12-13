"""Reject cross-stream substitution without advancing the cursor."""
import json
from observation_bound_v27 import Bound,digest
from replay_v3 import replay
def main():
 n=0
 for seed in range(38000,38016,2):
  a,b=replay(seed)[1:],replay(seed+1)[1:];s=Bound({'a':tuple(map(digest,a)),'b':tuple(map(digest,b))})
  for i,f in enumerate(a,1):
   actor=f['observation']['agent']
   if i<=len(b) and digest(b[i-1])!=digest(f):assert not s.admit('a',b[i-1],i,actor);n+=1
   assert s.admit('a',f,i,actor)
 print(json.dumps(dict(protocol='eden-observation-v28',cross_stream_denied=n,authority=False,caveat='Synthetic retained frame hashes only.')))
if __name__=='__main__':main()
