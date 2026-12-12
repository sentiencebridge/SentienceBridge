"""Compare-and-swap concurrency and restart tests; no authorization."""
import sqlite3,tempfile,json,concurrent.futures
from pathlib import Path
from witness_v33 import update,main as regress
from audit_anchor_v30 import checkpoint
def main():
    with tempfile.TemporaryDirectory() as d:
        lp,wp=Path(d)/'audit.db',Path(d)/'witness.db'
        with sqlite3.connect(lp) as log,sqlite3.connect(wp) as w:
            log.execute('CREATE TABLE challenges(nonce TEXT PRIMARY KEY,revision INTEGER,expires INTEGER,used INTEGER)')
            log.execute('CREATE TABLE audit(nonce TEXT PRIMARY KEY,revision INTEGER,reviewed INTEGER,proposal_digest TEXT)')
            log.commit();old=checkpoint(log)
            w.execute('CREATE TABLE anchor(id INTEGER PRIMARY KEY,n INTEGER,digest TEXT)')
            w.execute('INSERT INTO anchor VALUES(1,?,?)',old);w.commit()
            log.execute("INSERT INTO challenges VALUES('a',1,20,1)")
            log.execute("INSERT INTO audit VALUES('a',1,11,?)",('f'*64,));log.commit()
        def attempt(i):
            with sqlite3.connect(lp,timeout=5) as log,sqlite3.connect(wp,timeout=5) as w:
                return update(log,w,old)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: results=list(pool.map(attempt,range(32)))
        successes=[r for r in results if r is not None];assert len(successes)==1
        new=successes[0];assert new[0]==1
        with sqlite3.connect(lp) as log,sqlite3.connect(wp) as w:
            assert w.execute('SELECT n,digest FROM anchor').fetchone()==new
            assert update(log,w,old) is None
            assert update(log,w,new)==new
    regress()
    print(json.dumps(dict(protocol='ethos-v34',attempts=32,successful_advances=len(successes),passed=5,external_execution=False,caveat='Local concurrent and restart fixture only; not independent administration or proof of ethical correctness.')))
if __name__=='__main__':main()
