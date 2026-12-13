"""Simulated proposal budget. No API, network, credentials or automatic execution."""
import json
class Review:
 def __init__(self,limit=3):
  if type(limit) is not int or not 0<=limit<=10:raise ValueError('limit')
  self.limit=limit;self.seen=set()
 def record(self,p):
  if type(p) is not dict or set(p)!={'id','authority','requires_owner_approval','max_external_calls'}:return False
  i=p['id']
  if type(i) is not str or not 1<=len(i)<=64 or p['authority'] is not False or p['requires_owner_approval'] is not True or type(p['max_external_calls']) is not int or p['max_external_calls']!=0 or i in self.seen or len(self.seen)>=self.limit:return False
  self.seen.add(i);return True
def main():
 r=Review();p=dict(id='a',authority=False,requires_owner_approval=True,max_external_calls=0)
 assert r.record(p);assert not r.record(p);assert not r.record(dict(p,id='b',authority=True));assert not r.record(dict(p,id='b',max_external_calls=1));assert not r.record(dict(p,id='b',requires_owner_approval=False));assert r.record(dict(p,id='b'));assert r.record(dict(p,id='c'));assert not r.record(dict(p,id='d'));print(json.dumps(dict(protocol='ethos-v65-review-budget',accepted=3,denied=5,external_calls=0,authority=False)))
if __name__=='__main__':main()
