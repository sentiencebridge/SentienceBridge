import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle64Test(unittest.TestCase):
    def test_hard_negative_and_local_role_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v64.json").read_text()))}
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(len(by),15)
        self.assertGreater(g["hard_related_exact"],g["control_related_exact"])
        self.assertLess(g["hard_related_exact"],g["related_oracle"])
        self.assertEqual(g["promotion"],0)
        self.assertGreater(k["local_pair_exact"],k["absolute_pair_exact"])
        self.assertLess(k["local_singleton_exact"],k["held_singleton_n_per_arm"])
        self.assertEqual(k["local_errors"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertGreater(by["integrated-reasoning"]["held_risk"],.075)
        self.assertEqual(by["hestia"]["tests_passed"],48)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,65)],tmp),{"snapshots":31,"observations":439,"unique_records":344})
