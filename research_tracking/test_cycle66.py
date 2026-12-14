import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle66Test(unittest.TestCase):
    def test_contextual_and_singleton_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v66.json").read_text()))}
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(len(by),15)
        self.assertGreater(g["contextual_related_exact"],g["bow_related_exact"])
        self.assertLess(g["seed1_contextual_related"],g["seed1_bow_related"])
        self.assertEqual(g["promotion"],0)
        self.assertGreater(k["isolated_singleton_exact"],k["control_singleton_exact"])
        self.assertEqual(k["isolated_relation_exact"],k["control_relation_exact"])
        self.assertEqual(k["isolated_errors"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["held_target_met"],0)
        self.assertEqual(by["hestia"]["tests_passed"],50)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,67)],tmp),{"snapshots":33,"observations":469,"unique_records":374})
