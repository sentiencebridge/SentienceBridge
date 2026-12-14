import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle56Test(unittest.TestCase):
    def test_memory_generation_and_scope_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v56.json").read_text()))}
        self.assertEqual(len(by),15)
        g,k=by["genesis-eden"],by["kronos"]
        self.assertGreater(g["copy_query_exact"],g["attention_query_exact"])
        self.assertGreater(g["copy_query_exact"],g["v37_query_exact"])
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["held_supported_correct_across_seeds"],k["held_supported_unique_n"]*k["seeds"])
        self.assertEqual(k["paraphrase_supported_accepted"],0)
        self.assertEqual(k["confirmed_seeds"],1)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["held_target_met"],0)
        self.assertEqual(by["hestia"]["tests_passed"],38)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,57)],tmp),{"snapshots":23,"observations":319,"unique_records":224})
