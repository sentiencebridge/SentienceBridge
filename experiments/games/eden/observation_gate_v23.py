"""Fail closed on absent or invalid current observation before neural recall is used."""
import json
from replay_v3 import replay
def usable(o,agent):
 return type(o) is dict and o.get('agent')==agent and type(o.get('cargo')) is int and o['cargo'] in (0,1)
def main():
 total=0
 for seed in range(33000,33016):
  for f in replay(seed)[1:]:
   o=f['observation'];a=o['agent'];assert usable(o,a);total+=1
   for bad in (None,{},dict(o,cargo=None),dict(o,cargo=True),dict(o,cargo=2),dict(o,agent='B' if a=='A' else 'A')):
    assert not usable(bad,a)
 print(json.dumps(dict(protocol='eden-observation-v23',valid=total,invalid_withheld=total*6,authority=False,caveat='Local observation input gate; not neural recall accuracy or live control.')))
if __name__=='__main__':main()
