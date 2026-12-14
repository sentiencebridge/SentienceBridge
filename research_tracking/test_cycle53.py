import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle53Test(unittest.TestCase):
    def test_matched_ablation_and_experience_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v53.json").read_text()))}
        self.assertEqual(len(by),15)
        g,k=by["genesis-eden"],by["kronos"]
        self.assertLess(g["audit_pointer"],g["audit_control"])
        self.assertEqual(g["promotion"],0)
        self.assertGreater(k["sequence_correct"],k["last_only_correct"])
        self.assertGreater(k["sequence_correct"],k["earlier_removed_correct"])
        self.assertEqual(k["held_seed_observations"],k["held_unique_n"]*k["seeds"])
        self.assertEqual(k["confirmed_seeds"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["confirmed"],0)
        self.assertEqual(by["hestia"]["tests_passed"],28)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,54)],tmp),{"snapshots":20,"observations":274,"unique_records":179})
