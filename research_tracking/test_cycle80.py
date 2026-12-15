import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle80Test(unittest.TestCase):
    def test_reviewed_evidence(self):
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v80.json').read_text()))
        by={r['track']:r for r in rows}
        self.assertEqual(len(by),19)
        self.assertEqual(by['genesis']['metrics']['contrastive_replay'],192)
        self.assertEqual(by['eden']['metrics']['present']-by['eden']['metrics']['hard_correct'],8)
        self.assertEqual(by['phi']['metrics']['accepted'],by['phi']['metrics']['exact'])
        self.assertLess(by['genesis-eden']['metrics']['pooled_write'],by['genesis-eden']['metrics']['last_token_write'])
        self.assertEqual(by['athena']['metrics']['live_server_test'],0)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),19)
            self.assertEqual(ids,import_snapshot(rows,tmp))
