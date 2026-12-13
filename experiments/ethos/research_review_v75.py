"""V75: bind witness attestations to single-use challenge and head; local fixture keys only."""
import json,hmac,hashlib,re
from research_review_v73 import witnesses
def tag(key,head,actor,nonce):
 return hmac.new(key,json.dumps(['v75',head,actor,nonce],separators=(',',':')).encode(),hashlib.sha256).hexdigest()
class Gate:
 def __init__(self,keys):self.keys=dict(keys);self.used=set()
 def verify(self,head,nonce,rows):
  if type(nonce) is not str or not re.fullmatch('[0-9a-f]{32}',nonce) or nonce in self.used or len(self.used)>=128:return False
  if type(rows) is not list or any(type(r) is not dict or set(r)!={'head','witness','nonce','tag'} for r in rows):return False
  if not witnesses(head,[{k:r[k] for k in ('head','witness')} for r in rows]):return False
  if any(r['nonce']!=nonce or r['witness'] not in self.keys or type(r['tag']) is not str or not hmac.compare_digest(r['tag'],tag(self.keys[r['witness']],head,r['witness'],nonce)) for r in rows):return False
  self.used.add(nonce);return True
if __name__=='__main__':
 keys={'A':b'local-a','B':b'local-b'};g=Gate(keys);head='a'*64;n='1'*32
 rows=[dict(head=head,witness=a,nonce=n,tag=tag(k,head,a,n)) for a,k in keys.items()]
 assert not g.verify(head,'2'*32,rows)
 assert not g.verify('b'*64,n,rows)
 assert not g.verify(head,n,[rows[0],dict(rows[1],tag=rows[0]['tag'])])
 assert g.verify(head,n,rows)
 assert not g.verify(head,n,rows)
 print(json.dumps(dict(protocol='ethos-v75',denied=4,accepted=1,authority=False,external_calls=0,caveat='Local in-memory nonce store and synthetic HMAC keys; no distributed replay protection or independence proof.')))
