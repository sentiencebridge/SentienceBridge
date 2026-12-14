import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle67Test(unittest.TestCase):
    def test_reviewed_results_and_limits(self):
        p=Path(__file__).parent
        rows=validate_snapshot(json.loads((p/"cycle-v67.json").read_text()))
        by={r["track"]:r["metrics"] for r in rows}
        self.assertEqual(len(by),15)
        g,k,i=by["genesis-eden"],by["kronos"],by["integrated-reasoning"]
        self.assertGreater(g["ranked_related_exact"],g["contextual_related_exact"])
        self.assertLess(g["reserved_prompt_n"],10)
        self.assertEqual(g["promotion"],0)
        self.assertGreater(k["isolated_singleton_exact"],k["control_singleton_exact"])
        self.assertGreaterEqual(k["isolated_relation_exact"],k["control_relation_exact"])
        self.assertEqual(k["series_exact"],600)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(i["held_target_met"],1)
        self.assertEqual(i["stream_certificate"],0)
        with tempfile.TemporaryDirectory() as tmp:
            first=import_snapshot(rows,tmp)
            self.assertEqual(len(set(first)),15)
            self.assertEqual(first,import_snapshot(rows,tmp))
