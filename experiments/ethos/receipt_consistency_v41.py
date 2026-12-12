"""An authenticated receipt is insufficient unless it matches the retained log prefix."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_receipt_v40 import receipt,verify as authentic,main as regress
from audit_anchor_v32 import advance
from audit_anchor_v30 import checkpoint
DOMAIN='ethos-fixture-v40'
def accept(db,key,old,new,tag):
    return authentic(key,DOMAIN,new,tag,old) and advance(db,old)==new
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'audit.db') as c:
            c.execute('CREATE TABLE challenges(nonce TEXT PRIMARY KEY,revision INTEGER,expires INTEGER,used INTEGER)')
            c.execute('CREATE TABLE audit(nonce TEXT PRIMARY KEY,revision INTEGER,reviewed INTEGER,proposal_digest TEXT)');c.commit()
            old=checkpoint(c);key=secrets.token_bytes(32)
            c.execute("INSERT INTO challenges VALUES('a',1,20,1)");c.execute("INSERT INTO audit VALUES('a',1,11,?)",('f'*64,));c.commit()
            new=checkpoint(c);tag=receipt(key,DOMAIN,new)
            assert accept(c,key,old,new,tag)
            forged=(new[0],'b'*64);assert authentic(key,DOMAIN,forged,receipt(key,DOMAIN,forged),old)
            assert not accept(c,key,old,forged,receipt(key,DOMAIN,forged))
            assert not accept(c,key,new,old,receipt(key,DOMAIN,old))
            c.execute("UPDATE audit SET proposal_digest=? WHERE nonce='a'",('e'*64,));c.commit()
            assert not accept(c,key,new,new,tag)
    regress()
    print(json.dumps(dict(protocol='ethos-v41',passed=5,external_execution=False,caveat='Local authenticated consistency fixture; shared key and retained anchor remain trusted. No authority.')))
if __name__=='__main__':main()
