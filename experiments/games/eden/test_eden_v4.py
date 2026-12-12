import unittest,tempfile,random
from pathlib import Path
from journal_v2 import Session
from world_v2 import WorldV2,adaptive_plan,AGENTS
from adapters_v2 import proposal
from grounded_v4 import allowed,packet,execute
class V4(unittest.TestCase):
    def test_all_masked_actions_valid(self):
        for seed in range(8):
            w=WorldV2(seed);rng=random.Random(seed)
            while not(w.terminated or w.truncated):
                a=w.active;o=w.observe(a);out=w.step(a,rng.choice(allowed(o)))
                self.assertNotIn(out["event"],("blocked","unavailable"))
    def test_packet_and_gate(self):
        with tempfile.TemporaryDirectory() as d:
            s=Session(Path(d)/"e.db",17)
            o=s.world.observe("A");p=packet(o,{})
            self.assertEqual(p["allowed_actions"],list(allowed(o)))
            self.assertNotIn("sources",p["observation"])
            before=s.world.snapshot()
            with self.assertRaises(ValueError):execute(s,proposal(o,"deliver"))
            self.assertEqual(s.world.snapshot(),before)
            out=execute(s,proposal(o,"wait"));self.assertEqual(out["tick"],1)
            with self.assertRaises(ValueError):execute(s,proposal(o,"wait"))
            s.set_paused(True)
            with self.assertRaises(ValueError):execute(s,proposal(s.world.observe("B"),"wait"))
            s.close()
    def test_journal_policy_replay(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"e.db";s=Session(p,17);rng=random.Random(17)
            for _ in range(40):
                a=s.world.active;o=s.world.observe(a);act=adaptive_plan(o,s.maps[a],rng)
                execute(s,proposal(o,act if act in allowed(o) else "wait"))
            snap=s.world.snapshot();s.close();s=Session(p);self.assertEqual(s.world.snapshot(),snap);s.close()
if __name__=="__main__":unittest.main()
