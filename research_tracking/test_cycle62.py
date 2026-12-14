import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle62Test(unittest.TestCase):
    def test_context_selection_and_order_independent_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v62.json").read_text()))}
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(len(by),15)
        self.assertEqual(g["prefix_raw"],0)
        self.assertEqual(g["prefix_filtered"],g["prefix_oracle"])
        self.assertEqual(g["interleaved_noise_filtered"],g["interleaved_noise_oracle"])
        self.assertGreater(g["interleaved_noise_filtered"],g["interleaved_noise_last_two"])
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["retrieval_correct"],k["held_seed_observations"])
        self.assertLess(k["property_correct"],k["held_seed_observations"])
        self.assertEqual(k["confirmed_seeds"],2)
        self.assertEqual(k["held_errors"],0)
        self.assertEqual(k["held_unsupported_accepted"],0)
        self.assertGreater(k["held_pre_guard_unsupported"],0)
        self.assertEqual(k["held_ambiguity_passed_guard"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["held_target_met"],0)
        self.assertEqual(by["hestia"]["tests_passed"],46)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,63)],tmp),{"snapshots":29,"observations":409,"unique_records":314})
