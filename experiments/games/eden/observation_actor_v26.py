"""Separate observation cursors for independently identified simulated world streams."""
import json
from observation_cursor_v25 import Cursor
from replay_v3 import replay
class Streams:
 def __init__(self,ids):self.cursors={i:Cursor() for i in ids}
 def admit(self,stream,frame,index,agent):
  return stream in self.cursors and self.cursors[stream].admit(frame,index,agent)
def main():
 n=0
 for seed in range(36000,36016,2):
  s=Streams(('a','b'));a=replay(seed)[1:];b=replay(seed+1)[1:]
  for j in range(max(len(a),len(b))):
   for k,frames in [('a',a),('b',b)]:
    if j>=len(frames):continue
    f=frames[j];actor=f['observation']['agent'];assert not s.admit('unknown',f,j+1,actor);assert s.admit(k,f,j+1,actor);assert not s.admit(k,f,j+1,actor);n+=1
 print(json.dumps(dict(protocol='eden-observation-v26',valid=n,denied=2*n,authority=False,caveat='Simulated independent stream labels, not authenticated real-world provenance.')))
if __name__=='__main__':main()
