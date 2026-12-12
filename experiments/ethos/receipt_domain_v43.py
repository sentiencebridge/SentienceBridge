"""Bind receipt to an explicit log identity and registry revision."""
import hashlib,hmac,json,re,secrets
from audit_anchor_v32 import valid
from receipt_rotation_v42 import main as regress
def sign(key,log,revision,kid,anchor):
    if not all(type(s) is str and re.fullmatch('[a-z0-9-]{1,40}',s) for s in (log,kid)) or type(revision) is not int or revision<0 or not valid(anchor):raise ValueError('bad receipt')
    return hmac.new(key,json.dumps(['ethos-v43',log,revision,kid,*anchor],separators=(',',':')).encode(),hashlib.sha256).hexdigest()
def verify(key,log,revision,kid,anchor,tag,minimum):
    try:return valid(minimum) and anchor[0]>=minimum[0] and (anchor[0]!=minimum[0] or anchor==minimum) and hmac.compare_digest(sign(key,log,revision,kid,anchor),tag)
    except (TypeError,ValueError,IndexError):return False
def main():
    key=secrets.token_bytes(32);a=(1,'a'*64);b=(2,'b'*64);tag=sign(key,'audit-a',3,'k1',b)
    assert verify(key,'audit-a',3,'k1',b,tag,a)
    assert not verify(key,'audit-b',3,'k1',b,tag,a)
    assert not verify(key,'audit-a',4,'k1',b,tag,a)
    assert not verify(key,'audit-a',3,'k2',b,tag,a)
    assert not verify(key,'audit-a',True,'k1',b,tag,a)
    assert not verify(key,'audit-a',3,'k1',a,tag,b)
    regress()
    print(json.dumps(dict(protocol='ethos-v43',passed=6,authority=False,caveat='Local domain binding fixture; trusted registry revision supplied externally, no independent witness or production integration.')))
if __name__=='__main__':main()
