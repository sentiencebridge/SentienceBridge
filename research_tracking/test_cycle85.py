import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle85Test(unittest.TestCase):
    def test_reviewed_runtime(self):
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v85.json').read_text()))
        by={r['track']:r['metrics'] for r in rows}
        self.assertEqual(len(by),19)
        self.assertGreater(by['genesis']['hard_replay'],by['genesis']['control'])
        self.assertEqual(by['genesis']['retention_candidate'],by['genesis']['retention_control'])
        self.assertEqual(by['eden']['accepted_correct'],by['eden']['alias_present'])
        self.assertEqual(by['eden']['false_accept'],0)
        self.assertGreater(by['genesis-eden']['candidate_write'],by['genesis-eden']['control_write'])
        self.assertLess(by['genesis-eden']['seed2_candidate'],by['genesis-eden']['seed2_control'])
        self.assertEqual(by['phi']['two_corrupt_exact'],256)
        self.assertEqual(by['phi']['wrong_accepted'],0)
        self.assertLess(by['cognitive-exchange']['reversal_multi'],by['cognitive-exchange']['reversal_single'])
        self.assertGreater(by['cognitive-exchange']['reversal_multi'],by['cognitive-exchange']['reversal_fixed'])
        self.assertEqual(by['integrated-reasoning']['confirmed'],0)
        self.assertEqual(by['athena']['live_server_test'],0)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),19)
            self.assertEqual(ids,import_snapshot(rows,tmp))
