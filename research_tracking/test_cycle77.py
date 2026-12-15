import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle77Test(unittest.TestCase):
    def test_matched_phi_and_retention(self):
        root=Path(__file__).parent
        rows=validate_snapshot(json.loads((root/'cycle-v77.json').read_text()))
        by={r['track']:r for r in rows};self.assertEqual(len(by),16)
        o=by['omega']['metrics'];p=by['phi']['metrics'];g=by['genesis-eden']['metrics'];k=by['kronos']['metrics']
        self.assertGreater(o['phi_brier'],o['control_brier'])
        self.assertEqual(o['phi_regressed_groups'],16)
        self.assertEqual(p['recurrence_exact'],p['recurrence_n'])
        self.assertGreater(p['fibonacci_mean_error'],p['golden_mean_error'])
        self.assertGreater(g['reversed_candidate'],g['reversed_control'])
        self.assertLess(k['candidate_exact'],k['control_exact'])
        self.assertEqual(by['athena']['metrics']['live_server_test'],0)
        self.assertEqual(by['atlas']['version'],'V61')
        self.assertEqual(by['integrated-reasoning']['version'],'V55')
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),16)
            self.assertEqual(ids,import_snapshot(rows,tmp))
