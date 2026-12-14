import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle58Test(unittest.TestCase):
    def test_semantic_roles_and_style_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v58.json").read_text()))}
        self.assertEqual(len(by),15)
        g,k=by["genesis-eden"],by["kronos"]
        self.assertGreater(g["transfer_exact"],g["random_exact"])
        self.assertLess(g["transfer_style1_exact"],g["transfer_style0_exact"])
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["held_generated_exact"],k["held_supported_variants_per_seed"]*k["seeds"])
        self.assertEqual(k["held_unsupported_rejected"]+k["held_unsupported_accepted"],k["held_unsupported_variants_per_seed"]*k["seeds"])
        self.assertEqual(k["held_missing_accepted"],0)
        self.assertEqual(k["confirmed_seeds"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["held_target_met"],0)
        self.assertEqual(by["hestia"]["tests_passed"],42)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,59)],tmp),{"snapshots":25,"observations":349,"unique_records":254})
