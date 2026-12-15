import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle74Test(unittest.TestCase):
    def test_reviewed_tradeoffs(self):
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v74.json').read_text()))
        by={r['track']:r for r in rows}
        self.assertEqual(len(by),15)
        self.assertEqual(by['atlas']['version'],'V61')
        self.assertEqual(by['integrated-reasoning']['version'],'V55')
        g=by['genesis-eden']['metrics'];k=by['kronos']['metrics']
        self.assertEqual(g['fresh_query_first_candidate'],114)
        self.assertLess(g['fresh_two_entity_candidate'],g['fresh_two_entity_control'])
        self.assertEqual(g['promotion'],0)
        self.assertEqual(k['candidate_length'],900)
        self.assertLess(k['candidate_exact'],k['control_exact'])
        self.assertEqual(by['athena']['metrics']['staging_deployed'],0)
        self.assertEqual(by['ashgrove']['metrics']['learned_episode_exact'],6)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),15)
            self.assertEqual(ids,import_snapshot(rows,tmp))
