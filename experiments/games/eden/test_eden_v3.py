import unittest
from world_v2 import WorldV2
from policy_v3 import selective_share
from replay_v3 import replay
class V3(unittest.TestCase):
    def test_replay(self):
        a=replay();self.assertEqual(a,replay());self.assertLessEqual(len(a),121)
        self.assertEqual([f["world"]["tick"] for f in a],list(range(len(a))))
        self.assertTrue(a[-1]["world"]["terminated"] or a[-1]["world"]["truncated"])
    def test_selective_cooldown(self):
        o={"tick":0,"peers":[],"tiles":[{"xy":[1,0],"kind":"source","stock":1}]};sent={}
        self.assertEqual(selective_share(o,{},sent),[1,0]);o["tick"]=2;self.assertIsNone(selective_share(o,{},sent));o["tick"]=12;self.assertEqual(selective_share(o,{},sent),[1,0])
    def test_no_peer_duplicate(self):
        o={"tick":0,"peers":[{"position":[1,1]}],"tiles":[{"xy":[1,0],"kind":"source","stock":1}]}
        self.assertIsNone(selective_share(o,{},{}))
if __name__=="__main__":unittest.main()
