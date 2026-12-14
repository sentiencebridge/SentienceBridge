import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle57Test(unittest.TestCase):
    def test_integration_and_scope_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v57.json").read_text()))}
        self.assertEqual(len(by),15)
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(g["transfer_exact"],g["held_seed_observations"])
        self.assertGreater(g["transfer_exact"],g["random_exact"])
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["held_generated_exact"],k["held_supported_variants_per_seed"]*k["seeds"])
        self.assertEqual(k["paraphrase_generated_exact"],k["paraphrase_supported_variants_per_seed"]*k["seeds"])
        self.assertGreater(k["held_unsupported_accepted"],0)
        self.assertEqual(k["confirmed_seeds"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["held_target_met"],0)
        self.assertEqual(by["hestia"]["tests_passed"],40)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,58)],tmp),{"snapshots":24,"observations":334,"unique_records":239})
