"""Local authenticated receipt fixture, not a deployed witness or public signature."""
import hashlib,hmac,json,secrets
from audit_anchor_v32 import valid
from audit_backup_v39 import main as regress
def receipt(key,domain,anchor):
    if not valid(anchor) or domain!='ethos-fixture-v40':raise ValueError('invalid receipt')
    payload=json.dumps([domain,*anchor],separators=(',',':')).encode()
    return hmac.new(key,payload,hashlib.sha256).hexdigest()
def verify(key,domain,anchor,tag,minimum):
    try:return valid(minimum) and anchor[0]>=minimum[0] and (anchor[0]!=minimum[0] or anchor==minimum) and hmac.compare_digest(receipt(key,domain,anchor),tag)
    except (TypeError,ValueError,IndexError):return False
def main():
    key=secrets.token_bytes(32);other=secrets.token_bytes(32);domain='ethos-fixture-v40';old=(0,'a'*64);new=(1,'b'*64);tag=receipt(key,domain,new)
    assert verify(key,domain,new,tag,old)
    assert not verify(other,domain,new,tag,old)
    assert not verify(key,domain,(1,'c'*64),tag,old)
    assert not verify(key,domain,old,receipt(key,domain,old),new)
    assert not verify(key,domain,(1,'c'*64),receipt(key,domain,(1,'c'*64)),new)
    assert not verify(key,'different',new,tag,old)
    assert not verify(key,domain,new,'invalid',old)
    regress()
    print(json.dumps(dict(protocol='ethos-v40',passed=7,external_execution=False,caveat='HMAC authenticates receipt to shared-key holders, not independent public proof or append-only consistency by itself. Local ephemeral key only.')))
if __name__=='__main__':main()
