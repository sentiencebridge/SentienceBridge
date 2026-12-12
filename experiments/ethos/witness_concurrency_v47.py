"""Concurrent authenticated forks: only one retained local witness advancement."""
import sqlite3,tempfile,secrets,json,concurrent.futures,threading
from pathlib import Path
from receipt_witness_v46 import update,main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def main():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'w.db';key=secrets.token_bytes(32);old=(0,'0'*64)
        with sqlite3.connect(p) as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
            c.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old))
        gate=threading.Barrier(8)
        def attempt(i):
            rows=[{'event':str(i)}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new)
            with sqlite3.connect(p,timeout=5) as c:
                gate.wait(timeout=5)
                return update(c,key,'a',1,'k1',old,new,tag,rows),new
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(attempt,range(8)))
        winners=[n for ok,n in results if ok];assert len(winners)==1
        with sqlite3.connect(p) as c:assert c.execute('SELECT n,digest FROM anchor').fetchone()==winners[0]
    regress()
    print(json.dumps(dict(protocol='ethos-v47',attempts=8,accepted=1,authority=False,caveat='Same-host SQLite fixture; not independent witness or joint rollback protection.')))
if __name__=='__main__':main()
