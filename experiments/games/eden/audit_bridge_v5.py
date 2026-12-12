"""Offline use of actual Ethos V43 receipt code from a pinned checkout."""
import hashlib,json,secrets
from replay_v3 import replay
from receipt_domain_v43 import sign,verify
def anchor(frames):
    if not 1<=len(frames)<=121:raise ValueError("invalid replay size")
    return (len(frames)-1,hashlib.sha256(json.dumps(frames,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest())
def main():
    frames=replay();key=secrets.token_bytes(32);old=anchor(frames[:1]);new=anchor(frames);tag=sign(key,"eden-replay",1,"fixture",new)
    assert verify(key,"eden-replay",1,"fixture",new,tag,old)
    assert not verify(key,"other-world",1,"fixture",new,tag,old)
    assert not verify(key,"eden-replay",2,"fixture",new,tag,old)
    altered=json.loads(json.dumps(frames));altered[-1]["world"]["delivered"]+=1
    assert not verify(key,"eden-replay",1,"fixture",anchor(altered),tag,old)
    print(json.dumps(dict(protocol="eden-ethos-v5",passed=4,frames=len(frames),authority=False,caveat="Actual shared V43 HMAC code, ephemeral test key and recorded replay digest; not live Ethos authorization or independent witness.")),flush=True)
if __name__=="__main__":main()
