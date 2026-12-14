import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle63Test(unittest.TestCase):
    def test_integrated_attention_and_directional_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v63.json").read_text()))}
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(len(by),15)
        self.assertEqual(g["mixed_general_exact"],g["mixed_general_oracle"])
        self.assertLess(g["related_general_exact"],g["related_general_oracle"])
        self.assertEqual(g["promotion"],0)
        self.assertGreater(k["confirmation_ordered_pairs"],0)
        self.assertEqual(k["ordered_pair_exact"],0)
        self.assertLess(k["ordered_relation_exact"],k["invariant_relation_exact"])
        self.assertEqual(k["ordered_errors"],0)
        self.assertEqual(k["invariant_errors"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["held_target_met"],0)
        self.assertEqual(by["hestia"]["tests_passed"],47)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,64)],tmp),{"snapshots":30,"observations":424,"unique_records":329})
