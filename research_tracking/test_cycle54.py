import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle54Test(unittest.TestCase):
    def test_question_binding_and_experience_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v54.json").read_text()))}
        self.assertEqual(len(by),15)
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(g["query_pair_contrast"],0)
        self.assertLess(g["fresh_contrast"],g["fresh_control"])
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["attention_correct"],k["retrieval_both"])
        self.assertEqual(k["held_seed_observations"],k["held_unique_n"]*k["seeds"])
        self.assertEqual(k["confirmed_seeds"],2)
        self.assertLess(k["earlier_removed_correct"],k["attention_correct"])
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["confirmed"],0)
        self.assertEqual(by["hestia"]["tests_passed"],32)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,55)],tmp),{"snapshots":21,"observations":289,"unique_records":194})
