import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle55Test(unittest.TestCase):
    def test_language_memory_and_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v55.json").read_text()))}
        self.assertEqual(len(by),15)
        g,k=by["genesis-eden"],by["kronos"]
        self.assertLess(g["query_exact"],g["query_baseline"])
        self.assertGreater(g["query_retrieval"],g["query_exact"])
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["held_joint_correct"],k["held_unique_n"]*k["seeds"])
        self.assertEqual(k["paraphrase_joint_correct"],k["paraphrase_unique_n"]*k["seeds"])
        self.assertEqual(k["confirmed_seeds"],2)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["confirmed"],0)
        self.assertEqual(by["hestia"]["tests_passed"],35)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,56)],tmp),{"snapshots":22,"observations":304,"unique_records":209})
