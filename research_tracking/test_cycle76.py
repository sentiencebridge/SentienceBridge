import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle76Test(unittest.TestCase):
    def test_extended_phi_and_legacy(self):
        root=Path(__file__).parent
        old=validate_snapshot(json.loads((root/'cycle-v75.json').read_text()))
        rows=validate_snapshot(json.loads((root/'cycle-v76.json').read_text()))
        by={r['track']:r for r in rows}
        self.assertEqual(len(old),15);self.assertEqual(len(rows),16)
        p=by['phi']['metrics'];self.assertLess(p['phi_excess'],p['sobol_excess'])
        self.assertLess(p['hybrid_exact'],p['recent_exact'])
        self.assertEqual(by['kronos']['metrics']['candidate_exact'],790)
        self.assertEqual(by['genesis-eden']['metrics']['promotion'],0)
        self.assertEqual(by['ashgrove']['metrics']['npc_save_browser_pass'],1)
        self.assertEqual(by['athena']['metrics']['staging_deployed'],0)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),16)
            self.assertEqual(ids,import_snapshot(rows,tmp))
