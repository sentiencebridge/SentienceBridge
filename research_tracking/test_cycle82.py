import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle82Test(unittest.TestCase):
    def test_reviewed_evidence(self):
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v82.json').read_text()))
        by={r['track']:r for r in rows}
        self.assertEqual(len(by),19)
        self.assertEqual(by['genesis']['metrics']['updates_actual'],200)
        self.assertEqual(by['eden']['metrics']['present'],by['eden']['metrics']['hard_correct'])
        self.assertGreater(by['eden']['metrics']['soft_correct'],by['eden']['metrics']['control_soft_correct'])
        self.assertEqual(by['phi']['metrics']['accepted'],by['phi']['metrics']['exact'])
        self.assertEqual(by['genesis-eden']['metrics']['control_write'],by['genesis-eden']['metrics']['candidate_write'])
        self.assertLess(by['genesis-eden']['metrics']['candidate_write_brier'],by['genesis-eden']['metrics']['control_write_brier'])
        self.assertGreater(by['cognitive-exchange']['metrics']['stable_gate'],by['cognitive-exchange']['metrics']['stable_fixed'])
        self.assertEqual(by['athena']['metrics']['live_server_test'],0)
        self.assertEqual(by['integrated-reasoning']['metrics']['confirmed'],0)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),19)
            self.assertEqual(ids,import_snapshot(rows,tmp))
