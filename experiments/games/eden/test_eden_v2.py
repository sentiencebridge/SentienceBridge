import unittest,tempfile,random,json
from pathlib import Path
from world_v2 import *
from learning_v2 import save,load
from benchmark_v1 import state
from adapters_v2 import *
from journal_v2 import Session
class EdenV2Tests(unittest.TestCase):
    def test_relocation_reproducible_and_disjoint(self):
        a,b=WorldV2(12),WorldV2(12);old=set(a.sources)
        for _ in range(36):
            a.step(a.active,"wait");b.step(b.active,"wait")
        self.assertEqual(a.snapshot(),b.snapshot());self.assertFalse(old&set(a.sources));self.assertEqual(a.relocations,1)
        self.assertEqual(a.delivered,0);self.assertEqual(len(a.sources),5)
    def test_stationary_control(self):
        w=WorldV2(12,False);old=dict(w.sources)
        for _ in range(72):w.step(w.active,"wait")
        self.assertEqual(w.sources,old);self.assertEqual(w.relocations,0)
    def test_message_scope_and_expiry(self):
        w=WorldV2(12);o=w.observe("A");tile=next(t for t in o["tiles"] if t["kind"] in ("source","floor"))
        before=w.snapshot()
        with self.assertRaises(ValueError):w.step("A","wait",[99,99])
        self.assertEqual(w.snapshot(),before)
        w.step("A","wait",tile["xy"]);msg=w.observe("B")["message"];self.assertEqual(msg["sender"],"A");self.assertEqual(msg["tile"],tile)
        msg["tile"]["xy"][0]=99;self.assertEqual(w.observe("B")["message"]["tile"],tile)
        for _ in range(12):w.step(w.active,"wait")
        self.assertIsNone(w.observe("B")["message"])
    def test_local_observation_overrides_peer(self):
        w=WorldV2(1);o=w.observe("A");tile=o["tiles"][0]
        o["message"]={"sender":"B","tick":o["tick"],"tile":dict(tile,kind="source",stock=1)}
        m={};incorporate(m,o,True);self.assertEqual(m[tuple(tile["xy"])]["kind"],tile["kind"])
        self.assertEqual(m[tuple(tile["xy"])]["origin"],"A")
    def test_checkpoint_roundtrip_and_bad_values(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"q.json";k=state(WorldV2(1).observe("A"));t={k:[.25]*7}
            save(path,t,160);self.assertEqual(load(path),(t,160))
            with self.assertRaises(ValueError):save(path,{k:[float("nan")]*7},160)
            self.assertEqual(load(path),(t,160))
            p=json.loads(path.read_text());p["rows"].append(p["rows"][0]);path.write_text(json.dumps(p))
            with self.assertRaises(ValueError):load(path)
    def test_adapter_gate_and_packet(self):
        o=WorldV2(1).observe("A");p=proposal(o,"wait")
        self.assertTrue(ethos_gate(o,p));self.assertFalse(ethos_gate(o,p,True))
        for change in ({"tick":1},{"action":"shell"},{"share":[99,99]},{"agent":"B"},{"extra":"x"}):self.assertFalse(ethos_gate(o,dict(p,**change)))
        q=cognitive_packet(o,{});self.assertNotIn("sources",q["observation"])
        self.assertEqual(genesis_packet(o)["remembered_tiles"],[])
        q["observation"]["tiles"].clear();self.assertTrue(o["tiles"])
    def test_journal_restart_around_change(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"v2.db";s=Session(path,17)
            for i in range(38):
                o=s.world.observe(s.world.active);tile=next(t for t in o["tiles"] if t["kind"] in ("source","floor"))
                s.step("wait",tile["xy"])
            before=s.world.snapshot();maps=s.maps;s.set_paused(True);s.close()
            t=Session(path);self.assertEqual(t.world.snapshot(),before);self.assertEqual(t.maps,maps)
            self.assertTrue(t.paused)
            with self.assertRaises(RuntimeError):t.step("wait")
            t.set_paused(False);t.step("wait");self.assertEqual(t.world.tick,39);t.close()
    def test_no_v1_database_migration(self):
        from journal_v1 import Session as V1
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"v1.db";s=V1(p,1);s.close()
            with self.assertRaises(ValueError):Session(p)
if __name__=="__main__":unittest.main(verbosity=2)
