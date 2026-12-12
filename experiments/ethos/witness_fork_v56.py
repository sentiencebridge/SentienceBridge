"""Authenticated competing multi-entry extensions cannot replace retained branch."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_monotonic_v51 import advance
from witness_registry_v55 import main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'w.db') as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
            old=(0,'0'*64);c.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));c.commit();key=secrets.token_bytes(32)
            a=[{'event':'a'},{'event':'b'}];b=[{'event':'a'},{'event':'c'}];head=extend(old,a);fork=extend(old,b)
            assert advance(c,key,'a',1,'k1',old,head,sign(key,'a',1,'k1',head),a)
            assert not advance(c,key,'a',1,'k1',old,fork,sign(key,'a',1,'k1',fork),b)
            assert c.execute('SELECT n,digest FROM anchor').fetchone()==head
            more=[{'event':'d'}];end=extend(head,more);assert advance(c,key,'a',1,'k1',head,end,sign(key,'a',1,'k1',end),more)
    regress();print(json.dumps(dict(protocol='ethos-v56',passed=4,authority=False,caveat='Trusted local witness fixture; not independent administration.')))
if __name__=='__main__':main()
