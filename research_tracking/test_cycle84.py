import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle84Test(unittest.TestCase):
    def test_reviewed_runtime(self):
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v84.json').read_text()))
        by={r['track']:r['metrics'] for r in rows}
        self.assertEqual(len(by),19)
        self.assertLess(by['genesis']['balanced_replay'],by['genesis']['control'])
        self.assertEqual(by['eden']['accepted_correct'],0)
        self.assertLess(by['genesis-eden']['candidate_write'],by['genesis-eden']['control_write'])
        self.assertLess(by['genesis-eden']['candidate_write_brier'],by['genesis-eden']['control_write_brier'])
        self.assertEqual(by['phi']['v11_replayed'],1)
        self.assertEqual(by['phi']['one_corrupt_consensus'],512)
        self.assertEqual(by['cognitive-exchange']['v9_replayed'],1)
        self.assertGreater(by['cognitive-exchange']['reversal_brier'],by['cognitive-exchange']['reversal_full_brier'])
        self.assertLess(by['kronos']['masked_exact'],by['kronos']['half_endpoint_exact'])
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),19)
            self.assertEqual(ids,import_snapshot(rows,tmp))
