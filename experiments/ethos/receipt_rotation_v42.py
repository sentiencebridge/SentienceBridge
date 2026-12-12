"""Key rotation test with explicit key identity and local revocation registry."""
import hashlib,hmac,secrets,json,re
from audit_anchor_v32 import valid
from receipt_consistency_v41 import main as regress
def sign(kid,key,anchor):
    if type(kid) is not str or not re.fullmatch('[a-z0-9-]{1,24}',kid) or not valid(anchor):raise ValueError('invalid receipt')
    return hmac.new(key,json.dumps(['ethos-v42',kid,*anchor],separators=(',',':')).encode(),hashlib.sha256).hexdigest()
def verify(registry,kid,anchor,tag,minimum):
    try:
        key,status=registry[kid]
        return status=='active' and valid(minimum) and valid(anchor) and anchor[0]>=minimum[0] and (anchor[0]!=minimum[0] or anchor==minimum) and hmac.compare_digest(sign(kid,key,anchor),tag)
    except (KeyError,TypeError,ValueError):return False
def main():
    a,b=secrets.token_bytes(32),secrets.token_bytes(32);old=(1,'a'*64);new=(2,'b'*64);reg={'k1':(a,'active'),'k2':(b,'active')}
    t=sign('k1',a,new);assert verify(reg,'k1',new,t,old)
    assert not verify(reg,'k2',new,t,old)
    reg['k1']=(a,'revoked');assert not verify(reg,'k1',new,t,old)
    t2=sign('k2',b,new);assert verify(reg,'k2',new,t2,old)
    assert not verify(reg,'unknown',new,t2,old)
    assert not verify(reg,'k2',old,sign('k2',b,old),new)
    regress()
    print(json.dumps(dict(protocol='ethos-v42',passed=6,external_execution=False,caveat='Local in-memory key registry and ephemeral secrets; receipt authentication does not prove log consistency, tested separately in V41. No independent witness.')))
if __name__=='__main__':main()
