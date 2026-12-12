"""Strict domain-bound prefix receipt; fixture only."""
import json,secrets
from audit_anchor_v32 import valid
from receipt_domain_v43 import sign,verify
from receipt_prefix_v44 import extend,main as regress
def accept(key,log,revision,kid,old,new,tag,entries):
    if not valid(old) or not valid(new) or type(entries) is not list or len(entries)>256 or new[0]-old[0]!=len(entries):return False
    try:return verify(key,log,revision,kid,new,tag,old) and extend(old,entries)==new
    except (ValueError,TypeError,OverflowError,RecursionError):return False
def main():
    k=secrets.token_bytes(32);old=(0,'0'*64);rows=[{'event':'first'},{'event':'second'}];new=extend(old,rows)
    tag=sign(k,'world-a',1,'k1',new)
    assert accept(k,'world-a',1,'k1',old,new,tag,rows)
    assert not accept(k,'world-b',1,'k1',old,new,tag,rows)
    assert not accept(k,'world-a',2,'k1',old,new,tag,rows)
    assert not accept(k,'world-a',1,'k1',old,new,tag,rows[::-1])
    assert not accept(k,'world-a',1,'k1',old,new,tag,tuple(rows))
    assert not accept(k,'world-a',1,'k1',(False,'0'*64),new,tag,rows)
    assert not accept(k,'world-a',1,'k1',old,new,tag,rows[:1])
    regress()
    print(json.dumps(dict(protocol='ethos-v45',passed=7,authority=False,caveat='Local bounded hash chain plus HMAC; no independently administered witness.')))
if __name__=='__main__':main()
