"""Reject stale registry revisions in a retained local witness.
The registry update is a trusted fixture operation, not key rotation authority.
"""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_monotonic_v51 import advance
from witness_reopen_v53 import main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def main():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'w.db';key=secrets.token_bytes(32);nextkey=secrets.token_bytes(32);old=(0,'0'*64);rows=[{'event':'one'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new)
        with sqlite3.connect(p) as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)');c.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));c.commit()
            c.execute('UPDATE anchor SET revision=2,kid=? WHERE log=?',('k2','a'));c.commit()
            assert not advance(c,key,'a',1,'k1',old,new,tag,rows)
            assert not advance(c,key,'a',2,'k2',old,new,tag,rows)
            assert c.execute('SELECT n,digest FROM anchor').fetchone()==old
            assert advance(c,nextkey,'a',2,'k2',old,new,sign(nextkey,'a',2,'k2',new),rows)
        with sqlite3.connect(p) as c:assert c.execute('SELECT revision,kid,n,digest FROM anchor').fetchone()==(2,'k2',*new)
    regress();print(json.dumps(dict(protocol='ethos-v54',passed=5,authority=False,caveat='Local trusted rotation fixture; no independent registry or joint rollback defense.')))
if __name__=='__main__':main()
