import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle75Test(unittest.TestCase):
    def test_reconciliation(self):
        root=Path(__file__).parent
        old={r['track']:r for r in validate_snapshot(json.loads((root/'cycle-v74.json').read_text()))}
        rows=validate_snapshot(json.loads((root/'cycle-v75.json').read_text()))
        by={r['track']:r for r in rows}
        self.assertEqual(len(by),15)
        self.assertEqual(old['omega']['version'],'V73')
        self.assertEqual(by['omega']['version'],'V74')
        self.assertEqual(by['omega']['source_run'],49426543270)
        self.assertAlmostEqual(by['omega']['metrics']['best_brier'],.2988134255203718)
        self.assertGreater(by['omega']['metrics']['candidate_brier'],by['omega']['metrics']['best_brier'])
        self.assertEqual(by['workbench']['metrics']['tests_passed'],1191)
        for key in by.keys()-{'omega','workbench'}:
            self.assertEqual(by[key],old[key])
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),15)
            self.assertEqual(ids,import_snapshot(rows,tmp))
