import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle61Test(unittest.TestCase):
    def test_routing_and_held_shift_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v61.json").read_text()))}
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(len(by),15)
        self.assertEqual(g["query_routed"],g["query_n"])
        self.assertLess(g["mixed_general_routed"],g["mixed_general_n"])
        self.assertEqual(g["mixed_general_hybrid_exact"],0)
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["property_correct"],k["held_seed_observations"])
        self.assertLess(k["retrieval_correct"],k["held_seed_observations"])
        self.assertEqual(k["confirmed_seeds"],2)
        self.assertGreater(k["held_errors"],0)
        self.assertGreater(k["held_unsupported_accepted"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["held_target_met"],0)
        self.assertEqual(by["hestia"]["tests_passed"],45)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,62)],tmp),{"snapshots":28,"observations":394,"unique_records":299})
