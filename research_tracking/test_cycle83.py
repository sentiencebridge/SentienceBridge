import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot

class Cycle83Test(unittest.TestCase):
    def test_held_evidence(self):
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v83.json').read_text()))
        by={r['track']:r['metrics'] for r in rows}
        self.assertEqual(len(by),19)
        self.assertLess(by['genesis']['inversion'],by['genesis']['control'])
        self.assertEqual(by['eden']['latest_address'],by['eden']['alias_present'])
        self.assertGreater(by['genesis-eden']['cycle_write_brier'],by['genesis-eden']['contrastive_write_write_brier'])
        self.assertGreater(by['phi']['cubic_exact'],by['phi']['cubic_control'])
        self.assertLess(by['omega']['tempered_brier'],by['omega']['sparse_consensus_brier'])
        self.assertLess(by['cognitive-exchange']['stable_pool'],by['cognitive-exchange']['stable_gate'])
        self.assertGreater(by['cognitive-exchange']['gradual_pool'],by['cognitive-exchange']['gradual_gate'])
        self.assertEqual(by['athena']['live_server_test'],0)
        self.assertEqual(by['integrated-reasoning']['confirmed'],0)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),19)
            self.assertEqual(ids,import_snapshot(rows,tmp))
