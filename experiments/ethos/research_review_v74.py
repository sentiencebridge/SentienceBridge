"""Local HMAC witness fixture; no production keys or external authority."""
import hmac,hashlib,json
from research_review_v73 import witnesses
def sign(key,head,actor):
 return hmac.new(key,('v74:'+actor+':'+head).encode(),hashlib.sha256).hexdigest()
def verify(head,records,keys):
 if not isinstance(records,list) or not all(isinstance(r,dict) and set(r)=={'head','witness','tag'} for r in records):return False
 if not witnesses(head,[{k:r[k] for k in ('head','witness')} for r in records]):return False
 return all(r['witness'] in keys and isinstance(r['tag'],str) and hmac.compare_digest(r['tag'],sign(keys[r['witness']],head,r['witness'])) for r in records)
if __name__=='__main__':
 keys={'A':b'fixtureA','B':b'fixtureB'};h='a'*64;rows=[dict(head=h,witness=a,tag=sign(k,h,a)) for a,k in keys.items()]
 assert verify(h,rows,keys)
 assert not verify('b'*64,rows,keys)
 assert not verify(h,[rows[0],rows[0]],keys)
 assert not verify(h,[rows[0],dict(rows[1],tag=rows[0]['tag'])],keys)
 assert not verify(h,rows,{'A':keys['A']})
 print(json.dumps(dict(protocol='ethos-v74',denied=4,authority=False,external_calls=0,caveat='Synthetic shared secrets; not deployed authentication or proof of independence.')))
