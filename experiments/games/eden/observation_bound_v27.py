"""Bind simulated stream frames to independently retained replay hashes."""
import hashlib,json
from observation_actor_v26 import Streams
from replay_v3 import replay
def digest(frame):return hashlib.sha256(json.dumps(frame,sort_keys=True,separators=(',',':')).encode()).hexdigest()
class Bound:
 def __init__(self,heads):self.heads=heads;self.streams=Streams(heads)
 def admit(self,stream,frame,index,agent):
  try:
   if type(index) is not int or index<1 or self.heads[stream][index-1]!=digest(frame):return False
   return self.streams.admit(stream,frame,index,agent)
  except (KeyError,IndexError,TypeError,ValueError):return False
def main():
 n=0
 for seed in range(37000,37016,2):
  a,b=replay(seed)[1:],replay(seed+1)[1:];s=Bound({'a':tuple(map(digest,a)),'b':tuple(map(digest,b))})
  for k,frames in [('a',a),('b',b)]:
   for i,f in enumerate(frames,1):
    agent=f['observation']['agent'];bad=dict(f,unexpected=True);assert not s.admit(k,bad,i,agent);assert s.admit(k,f,i,agent);assert not s.admit(k,f,i,agent);n+=1
 print(json.dumps(dict(protocol='eden-observation-v27',valid=n,denied=2*n,authority=False,caveat='Retained simulated replay hash fixture, not independent live-world evidence.')))
if __name__=='__main__':main()
