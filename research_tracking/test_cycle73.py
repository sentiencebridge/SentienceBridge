import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle73Test(unittest.TestCase):
    def test_reviewed_partial_cycle(self):
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v73.json').read_text()))
        by={r['track']:r for r in rows}
        self.assertEqual(len(by),15)
        self.assertEqual(by['atlas']['version'],'V61')
        self.assertEqual(by['integrated-reasoning']['version'],'V55')
        self.assertEqual(by['genesis-eden']['version'],'V55')
        self.assertEqual(by['kronos']['metrics']['candidate_length'],900)
        self.assertEqual(by['kronos']['metrics']['candidate_exact'],544)
        self.assertEqual(by['athena']['metrics']['staging_deployed'],0)
        self.assertEqual(by['ashgrove']['metrics']['learned_episode_exact'],6)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),15)
            self.assertEqual(ids,import_snapshot(rows,tmp))
