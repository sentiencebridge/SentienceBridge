"""Bounded full-prefix consistency validation; not a compact Merkle proof."""
import hashlib,json,secrets
from receipt_domain_v43 import sign,verify,main as regress
def extend(anchor,entries):
    n,digest=anchor
    if len(entries)>256:raise ValueError("extension bound")
    for entry in entries:
        raw=json.dumps(entry,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        if len(raw)>4096:raise ValueError("entry bound")
        digest=hashlib.sha256(b'ethos-prefix-v44\x00'+bytes.fromhex(digest)+len(raw).to_bytes(4,'big')+raw).hexdigest();n+=1
    return n,digest
def accept(key,old,new,tag,entries):
    try:return verify(key,'prefix-fixture',1,'fixture',new,tag,old) and extend(old,entries)==new
    except (ValueError,TypeError,OverflowError):return False
def main():
    key=secrets.token_bytes(32);old=(0,'0'*64);rows=[{'event':'a'},{'event':'b'}];new=extend(old,rows);tag=sign(key,'prefix-fixture',1,'fixture',new)
    assert accept(key,old,new,tag,rows)
    assert not accept(key,old,new,tag,rows[::-1])
    assert not accept(key,old,new,tag,rows[:1])
    forged=(2,'f'*64);assert not accept(key,old,forged,sign(key,'prefix-fixture',1,'fixture',forged),rows)
    assert not accept(key,old,new,tag,[{}]*257)
    mid=extend(old,rows[:1]);assert accept(key,mid,new,tag,rows[1:])
    regress()
    print(json.dumps(dict(protocol='ethos-v44',passed=6,authority=False,caveat='Hash-chain extension fixture, shared key and trusted retained anchor; not RFC9162 compliance or independent witness.')))
if __name__=='__main__':main()
