"""WAL-mode crash and checkpoint recovery in disposable SQLite fixtures."""
import sqlite3,tempfile,subprocess,sys,json
from pathlib import Path
from witness_v33 import update
from witness_restart_v36 import main as regress
from audit_anchor_v30 import checkpoint
def main():
    with tempfile.TemporaryDirectory() as d:
        lp,wp=Path(d)/'audit.db',Path(d)/'witness.db'
        with sqlite3.connect(lp) as log,sqlite3.connect(wp) as w:
            assert w.execute('PRAGMA journal_mode=WAL').fetchone()==('wal',)
            log.execute('CREATE TABLE challenges(nonce TEXT PRIMARY KEY,revision INTEGER,expires INTEGER,used INTEGER)')
            log.execute('CREATE TABLE audit(nonce TEXT PRIMARY KEY,revision INTEGER,reviewed INTEGER,proposal_digest TEXT)');log.commit();old=checkpoint(log)
            w.execute('CREATE TABLE anchor(id INTEGER PRIMARY KEY,n INTEGER,digest TEXT)')
            w.execute('INSERT INTO anchor VALUES(1,?,?)',old);w.commit()
            log.execute("INSERT INTO challenges VALUES('a',1,20,1)");log.execute("INSERT INTO audit VALUES('a',1,11,?)",('f'*64,));log.commit()
        for committed in (False,True):
            code="import sqlite3,sys,os; c=sqlite3.connect(sys.argv[1]); c.execute('BEGIN IMMEDIATE'); c.execute('UPDATE anchor SET n=99 WHERE id=1'); "+("c.commit(); " if committed else "")+"os._exit(23)"
            p=subprocess.run([sys.executable,'-c',code,str(wp)],timeout=10);assert p.returncode==23
            with sqlite3.connect(wp) as w:
                assert w.execute('SELECT n FROM anchor').fetchone()==((99 if committed else 0),)
                assert w.execute('PRAGMA integrity_check').fetchone()==('ok',)
                w.execute('UPDATE anchor SET n=0 WHERE id=1');w.commit()
        with sqlite3.connect(lp) as log,sqlite3.connect(wp) as w:
            new=update(log,w,old);assert new and new[0]==1
            assert update(log,w,old) is None
    regress()
    print(json.dumps(dict(protocol='ethos-v37',passed=9,external_execution=False,caveat='Local WAL process exit before and after commit; committed malicious write illustrates trusted witness boundary; not power-loss or independent witness.')))
if __name__=='__main__':main()
