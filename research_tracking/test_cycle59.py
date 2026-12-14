import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle59Test(unittest.TestCase):
    def test_operator_scope_and_independent_answer_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v59.json").read_text()))}
        self.assertEqual(len(by),15)
        g,k=by["genesis-eden"],by["kronos"]
        self.assertGreater(g["balanced_extra_broad"],g["baseline_extra_broad"])
        self.assertLess(g["balanced_interleaved"],g["baseline_interleaved"])
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["held_generated_exact"],k["held_supported_variants_per_seed"]*k["seeds"])
        self.assertEqual(k["held_unsupported_accepted"],0)
        self.assertEqual(k["held_mutation_n"],k["held_mutation_rejected"])
        self.assertEqual(k["held_structure_only_unsupported"],0)
        self.assertEqual(k["confirmed_seeds"],2)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertLessEqual(by["integrated-reasoning"]["held_risk"],.075)
        self.assertEqual(by["hestia"]["tests_passed"],43)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,60)],tmp),{"snapshots":26,"observations":364,"unique_records":269})
