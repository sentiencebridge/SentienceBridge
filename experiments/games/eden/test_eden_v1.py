import tempfile,unittest,random,sqlite3
from pathlib import Path
from world_v1 import *
from journal_v1 import Session
class EdenTests(unittest.TestCase):
    def test_seed_and_observation(self):
        a,b=World(17),World(17);self.assertEqual(a.snapshot(),b.snapshot())
        self.assertNotEqual(a.sources,World(18).sources)
        obs=a.observe("A");self.assertTrue(all(distance(tuple(t["xy"]),START[0])<=RADIUS for t in obs["tiles"]))
        self.assertNotIn("sources",obs);self.assertNotIn("by_agent",obs)
        obs["tiles"].clear();self.assertTrue(a.observe("A")["tiles"])
    def test_invalid_actions_and_order(self):
        w=World(1);before=w.snapshot()
        for action in ("network","execute","pause",{},None):
            with self.assertRaises(ValueError):w.step("A",action)
        with self.assertRaises(ValueError):w.step("B","wait")
        self.assertEqual(w.snapshot(),before)
    def test_collision_and_wall(self):
        w=World(2);w.step("A","south")
        self.assertEqual(w.step("B","north")["event"],"blocked")
        self.assertEqual(w.step("A","west")["event"],"blocked")
        self.assertEqual(len(set(w.pos.values())),2)
    def test_resource_conservation(self):
        w=World(3);p=next(iter(w.sources));w.pos["A"]=p
        self.assertEqual(w.step("A","collect")["event"],"collect")
        w.step("B","wait");self.assertEqual(w.step("A","collect")["event"],"unavailable")
        w.step("B","wait");w.pos["A"]=DEPOT
        self.assertEqual(w.step("A","deliver")["event"],"deliver")
        self.assertEqual(w.cargo["A"],0);self.assertEqual(w.delivered,1)
    def test_bounded_episode(self):
        w=World(4)
        for _ in range(LIMIT):w.step(w.active,"wait")
        self.assertTrue(w.truncated);self.assertFalse(w.terminated)
        with self.assertRaises(RuntimeError):w.step(w.active,"wait")
    def test_memory_restart_pause_and_stale_writer(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"eden.db";s=Session(path,17);rng=random.Random(1)
            for _ in range(12):
                a=s.world.active;s.step(plan(s.world.observe(a),s.maps[a],rng))
            before=s.world.snapshot();maps=s.maps;s.set_paused(True);s.close()
            s=Session(path);self.assertEqual(s.world.snapshot(),before);self.assertEqual(s.maps,maps)
            self.assertTrue(s.paused)
            with self.assertRaises(RuntimeError):s.step("wait")
            s.set_paused(False);t=Session(path);s.step("wait")
            with self.assertRaises(RuntimeError):t.step("wait")
            self.assertEqual(t.world.snapshot(),before);t.close();s.close()
    def test_tampered_history_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"eden.db";s=Session(path,1);s.step("wait");s.close()
            with sqlite3.connect(path) as db:db.execute("UPDATE turns SET observation='{}'")
            with self.assertRaises(ValueError):Session(path)
    def test_seed_validation(self):
        for v in (-1,2**32,True,"1"):
            with self.assertRaises(ValueError):World(v)
    def test_memory_kept_separately(self):
        w=World(8);m={a:{} for a in AGENTS};remember(m["A"],w.observe("A"));self.assertTrue(m["A"]);self.assertFalse(m["B"])
if __name__=="__main__":unittest.main(verbosity=2)
