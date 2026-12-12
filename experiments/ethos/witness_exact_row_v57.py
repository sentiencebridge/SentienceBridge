"""Reject ambiguous duplicate witness rows, leaving all rows intact."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_monotonic_v51 import advance
from witness_fork_v56 import main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'w.db') as c:
            # Deliberately malformed fixture without a unique log constraint.
            c.execute('CREATE TABLE anchor(log TEXT,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
            old=(0,'0'*64);c.executemany('INSERT INTO anchor VALUES(?,?,?,?,?)',[('a',1,'k1',*old)]*2);c.commit()
            key=secrets.token_bytes(32);rows=[{'event':'one'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new)
            before=c.execute('SELECT * FROM anchor').fetchall()
            assert not advance(c,key,'a',1,'k1',old,new,tag,rows)
            assert c.execute('SELECT * FROM anchor').fetchall()==before
            assert not c.in_transaction
    regress();print(json.dumps(dict(protocol='ethos-v57',passed=3,authority=False,caveat='Malformed local schema fixture; independent witness still absent.')))
if __name__=='__main__':main()
