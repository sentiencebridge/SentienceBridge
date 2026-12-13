"""Require sequential observed frames before admitting inputs to an experimental recall gate."""
import json
from observation_gate_v23 import usable
from replay_v3 import replay
def check(frame,index,expected,agent):
 return type(index) is int and index==expected and expected>0 and type(frame) is dict and usable(frame.get('observation'),agent)
def main():
 total=0
 for seed in range(34000,34016):
  for i,f in enumerate(replay(seed)[1:],1):
   a=f['observation']['agent'];assert check(f,i,i,a);total+=1
   assert not check(f,i-1,i,a);assert not check(f,i+1,i,a);assert not check(f,i,i,'B' if a=='A' else 'A')
 print(json.dumps(dict(protocol='eden-observation-v24',valid=total,stale_future_wrong_agent_denied=3*total,authority=False,caveat='Caller supplies trusted sequence cursor; local replay, not neural accuracy or real control.')))
if __name__=='__main__':main()
