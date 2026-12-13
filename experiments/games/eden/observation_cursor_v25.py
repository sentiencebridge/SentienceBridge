"""Stateful local cursor rejects duplicate and skipped observations."""
import json
from observation_sequence_v24 import check
from replay_v3 import replay
class Cursor:
 def __init__(self):self.next=1
 def admit(self,frame,index,agent):
  if not check(frame,index,self.next,agent):return False
  self.next+=1;return True
def main():
 total=0
 for seed in range(35000,35016):
  c=Cursor()
  for i,f in enumerate(replay(seed)[1:],1):
   a=f['observation']['agent'];assert not c.admit(f,i+1,a);assert c.admit(f,i,a);assert not c.admit(f,i,a);total+=1
 print(json.dumps(dict(protocol='eden-observation-v25',valid=total,duplicate_and_skip_denied=total*2,authority=False,caveat='Local stateful cursor, no claim of independently authenticated live observations.')))
if __name__=='__main__':main()
