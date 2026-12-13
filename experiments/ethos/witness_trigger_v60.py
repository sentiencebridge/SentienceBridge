"""Reject unexpected writes, including trigger writes outside the anchor table."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from receipt_chain_v45 import accept
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
from audit_anchor_v32 import valid
from witness_exact_row_v57 import main as regress
def advance(db,key,log,rev,kid,old,new,tag,entries):
    if db.in_transaction or not valid(old) or not valid(new) or new[0]<=old[0] or not accept(key,log,rev,kid,old,new,tag,entries):return False
    try:
        db.execute('BEGIN IMMEDIATE')
        before=db.execute('SELECT * FROM anchor ORDER BY log').fetchall()
        expected=[(l,r,k,*new) if (l,r,k,n,h)==(log,rev,kid,*old) else (l,r,k,n,h) for l,r,k,n,h in before]
        changes=db.total_changes
        cur=db.execute('UPDATE anchor SET n=?,digest=? WHERE log=? AND revision=? AND kid=? AND n=? AND digest=?',(*new,log,rev,kid,*old))
        if cur.rowcount!=1 or db.total_changes-changes!=1 or db.execute('SELECT * FROM anchor ORDER BY log').fetchall()!=expected:db.rollback();return False
        db.commit();return True
    except sqlite3.Error:db.rollback();return False
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'w.db') as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
            old=(0,'0'*64);c.executemany('INSERT INTO anchor VALUES(?,?,?,?,?)',[(a,1,'k1',*old) for a in ('a','b')]);c.commit()
            key=secrets.token_bytes(32);rows=[{'event':'one'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new);before=c.execute('SELECT * FROM anchor ORDER BY log').fetchall()
            c.execute("CREATE TRIGGER corrupt AFTER UPDATE ON anchor WHEN NEW.log='a' BEGIN UPDATE anchor SET n=99 WHERE log='b'; END");c.commit()
            assert not advance(c,key,'a',1,'k1',old,new,tag,rows);assert c.execute('SELECT * FROM anchor ORDER BY log').fetchall()==before
            c.execute('DROP TRIGGER corrupt');c.commit()
            c.execute('CREATE TABLE side_effect(value INTEGER)')
            c.execute("CREATE TRIGGER corrupt AFTER UPDATE ON anchor BEGIN INSERT INTO side_effect VALUES(99); END");c.commit()
            assert not advance(c,key,'a',1,'k1',old,new,tag,rows)
            assert c.execute('SELECT * FROM side_effect').fetchall()==[]
            assert c.execute('SELECT * FROM anchor ORDER BY log').fetchall()==before
            c.execute('DROP TRIGGER corrupt');c.commit()
            c.execute("CREATE TRIGGER corrupt AFTER UPDATE ON anchor BEGIN UPDATE anchor SET n=98 WHERE log='a'; UPDATE anchor SET n=1 WHERE log='a'; END");c.commit()
            assert not advance(c,key,'a',1,'k1',old,new,tag,rows)
            assert c.execute('SELECT * FROM anchor ORDER BY log').fetchall()==before
            c.execute('DROP TRIGGER corrupt');c.commit();assert advance(c,key,'a',1,'k1',old,new,tag,rows)
            assert c.execute("SELECT n,digest FROM anchor WHERE log='a'").fetchone()==new
    regress();print(json.dumps(dict(protocol='ethos-v60',passed=9,authority=False,caveat='Checks anchor and trigger change count; local trusted database, no defense against joint rollback or arbitrary malicious DB code.')))
if __name__=='__main__':main()
