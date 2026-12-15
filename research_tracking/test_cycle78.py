import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle78Test(unittest.TestCase):
    def test_independent_and_exchange_evidence(self):
        root=Path(__file__).parent
        rows=validate_snapshot(json.loads((root/'cycle-v78.json').read_text()))
        by={r['track']:r for r in rows}
        self.assertEqual(len(by),19)
        self.assertEqual(by['genesis']['version'],'G40')
        self.assertEqual(by['eden']['metrics']['false_accept'],0)
        self.assertEqual(by['phi']['metrics']['accepted'],by['phi']['metrics']['exact'])
        self.assertLess(by['cognitive-exchange']['metrics']['skewed_weighted_brier'],by['cognitive-exchange']['metrics']['skewed_unweighted_brier'])
        self.assertEqual(by['cognitive-exchange']['metrics']['authority'],0)
        with self.assertRaises(ValueError): validate_snapshot(rows[:-1])
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),19)
            self.assertEqual(ids,import_snapshot(rows,tmp))
