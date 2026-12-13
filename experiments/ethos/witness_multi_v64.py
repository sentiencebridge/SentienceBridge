"""Multiple independent log identities; retained head mismatch never accepted."""
import json,sqlite3,tempfile
from pathlib import Path
from witness_retained_v62 import checked
from witness_reopen_v63 import main as regress
def main():
 with tempfile.TemporaryDirectory() as d:
  a,b=[sqlite3.connect(Path(d)/f'{i}.db') for i in range(2)]
  try:
   heads={f'log-{i}':(i+1,'k1',i+1,format(i+1,'064x')) for i in range(16)}
   for db in (a,b):
    db.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
    db.executemany('INSERT INTO anchor VALUES(?,?,?,?,?)',[(name,*head) for name,head in heads.items()]);db.commit()
   for i,(name,head) in enumerate(heads.items()):
    assert checked(a,b,name,head)==head
    assert checked(a,b,name,heads[f'log-{(i+1)%16}']) is None
   b.execute('DELETE FROM anchor WHERE log=?',('log-0',));b.commit()
   assert checked(a,b,'log-0',heads['log-0']) is None
   assert checked(a,b,'log-1',heads['log-1'])==heads['log-1']
  finally:a.close();b.close()
 regress();print(json.dumps(dict(protocol='ethos-v64',logs=16,cross_log_denied=16,authority=False,caveat='Local fixtures, not external independent witness service.')))
if __name__=='__main__':main()
