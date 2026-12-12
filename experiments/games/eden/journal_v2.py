"""Host-owned persistent experiment session. Agent policies receive observations only."""
import sqlite3,json
from world_v2 import WorldV2 as World,AGENTS,incorporate,LIMIT
from adapters_v2 import proposal,ethos_gate
def encode(value):return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)
class Session:
    def __init__(self,path,seed=None):
        self.db=sqlite3.connect(path)
        try:
            self.db.execute("CREATE TABLE IF NOT EXISTS meta(id INTEGER PRIMARY KEY CHECK(id=1),version INTEGER NOT NULL,seed INTEGER NOT NULL,paused INTEGER NOT NULL CHECK(paused IN (0,1)))")
            self.db.execute("CREATE TABLE IF NOT EXISTS turns(tick INTEGER PRIMARY KEY,agent TEXT NOT NULL,observation TEXT NOT NULL,outcome TEXT NOT NULL)")
            row=self.db.execute("SELECT version,seed,paused FROM meta WHERE id=1").fetchone()
            if row is None:
                self.world=World(seed);self.db.execute("INSERT INTO meta VALUES(1,2,?,0)",(seed,));self.db.commit()
                self.paused=False
            else:
                version,stored,paused=row
                if version!=2 or (seed is not None and seed!=stored):raise ValueError("session identity mismatch")
                self.world=World(stored);self.paused=bool(paused)
            self.maps={a:{} for a in AGENTS}
            rows=self.db.execute("SELECT tick,agent,observation,outcome FROM turns ORDER BY tick LIMIT ?",(LIMIT+1,)).fetchall()
            if len(rows)>LIMIT:raise ValueError("oversized history")
            for tick,agent,obs,outcome in rows:
                if tick!=self.world.tick+1 or agent!=self.world.active or obs!=encode(self.world.observe(agent)):raise ValueError("inconsistent observation history")
                result=json.loads(outcome)
                if encode(self.world.step(agent,result["action"],result["share"]))!=outcome:raise ValueError("inconsistent action history")
                incorporate(self.maps[agent],json.loads(obs),True)
        except BaseException:
            self.db.close();raise
    def close(self):self.db.close()
    def set_paused(self,paused):
        if type(paused) is not bool:raise ValueError("invalid pause")
        with self.db:self.db.execute("UPDATE meta SET paused=? WHERE id=1",(int(paused),))
        self.paused=paused
    def step(self,action,share=None):
        # Single-writer session. A transaction rejects stale concurrent sessions.
        if self.paused:raise RuntimeError("paused")
        agent=self.world.active;obs=self.world.observe(agent)
        if not ethos_gate(obs,proposal(obs,action,share),self.paused):raise ValueError('proposal denied')
        import copy
        candidate=copy.deepcopy(self.world);out=candidate.step(agent,action,share)
        try:
            self.db.execute("BEGIN IMMEDIATE")
            n,latest=self.db.execute("SELECT count(*),coalesce(max(tick),0) FROM turns").fetchone()
            paused=self.db.execute("SELECT paused FROM meta WHERE id=1").fetchone()[0]
            if paused or n!=self.world.tick or latest!=self.world.tick:raise RuntimeError("paused or stale session")
            self.db.execute("INSERT INTO turns VALUES(?,?,?,?)",(out["tick"],agent,encode(obs),encode(out)));self.db.commit()
        except BaseException:self.db.rollback();raise
        self.world=candidate;incorporate(self.maps[agent],obs,True)
        return out
