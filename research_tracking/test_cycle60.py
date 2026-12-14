import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle60Test(unittest.TestCase):
    def test_hybrid_and_multidomain_limits(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v60.json").read_text()))}
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(len(by),15)
        self.assertGreater(g["hybrid_query"],g["lm_query"])
        self.assertEqual(g["hybrid_extra_broad"],g["lm_extra_broad"])
        self.assertEqual(g["broad_routed"],0)
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["retrieval_correct"],k["held_seed_observations"])
        self.assertLess(k["joint_correct"],k["answer_correct"])
        self.assertLess(k["seed2_accepted"],k["seed1_accepted"])
        self.assertEqual(k["accepted_errors"],0)
        self.assertEqual(k["confirmed_seeds"],2)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["held_target_met"],0)
        self.assertEqual(by["hestia"]["tests_passed"],44)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,61)],tmp),{"snapshots":27,"observations":379,"unique_records":284})
