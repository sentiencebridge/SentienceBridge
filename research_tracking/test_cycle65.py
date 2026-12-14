import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle65Test(unittest.TestCase):
    def test_contrastive_and_specialized_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v65.json").read_text()))}
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(len(by),15)
        self.assertGreater(g["contrastive_related_exact"],g["bce_related_exact"])
        self.assertLess(g["contrastive_fresh_exact"],g["bce_fresh_exact"])
        self.assertEqual(g["promotion"],0)
        self.assertGreater(k["specialized_pair_exact"],k["control_pair_exact"])
        self.assertLess(k["specialized_singleton_exact"],k["held_singleton_n_per_arm"])
        self.assertEqual(k["specialized_errors"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["held_target_met"],0)
        self.assertEqual(by["hestia"]["tests_passed"],49)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,66)],tmp),{"snapshots":32,"observations":454,"unique_records":359})
