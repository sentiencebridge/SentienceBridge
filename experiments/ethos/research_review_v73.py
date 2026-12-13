"""V73: bind independent witness attestations to retained head; review only."""
import json
from research_review_v71 import Gate,valid_heads
def witnesses(head,records):
 if not valid_heads({head}) or type(records) is not list or not 2<=len(records)<=8:return False
 ids=set()
 for r in records:
  if type(r) is not dict or set(r)!={'witness','head'} or type(r['witness']) is not str or not 1<=len(r['witness'])<=64 or r['head']!=head or r['witness'] in ids:return False
  ids.add(r['witness'])
 return True
def main():
 g=Gate(1);h='a'*64;p=dict(kind='research_proposal',digest=h,question='Which evidence is missing?',authority=False,requires_owner_approval=True,max_external_calls=0)
 a={'witness':'A','head':h};b={'witness':'B','head':h}
 for bad in [[a,a],[a], [a,dict(b,head='b'*64)], [a,dict(b,witness='')]]:assert not witnesses(h,bad)
 assert witnesses(h,[a,b]);r=g.submit(p,{h});assert r and g.inspect(r,{h}) and not g.inspect(r,{'b'*64})
 print(json.dumps(dict(protocol='ethos-v73',invalid_witness_sets_denied=4,authority=False,external_calls=0,caveat='Caller supplied witness IDs; no cryptographic or real-world independence proof.')))
if __name__=='__main__':main()
