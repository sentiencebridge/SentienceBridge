import json
import tempfile
import unittest
from pathlib import Path
from replay_history import replay
class Cycle48Test(unittest.TestCase):
    def test_frozen_audit_and_strict_policy(self):
        here=Path(__file__).parent
        rows={r["track"]:r for r in json.loads((here/"cycle-v48.json").read_text())}
        self.assertEqual(len(rows),14)
        self.assertEqual(rows["integrated-reasoning"]["metrics"]["held_correct"],282)
        self.assertEqual(rows["kronos"]["metrics"]["strict_accepted"],0)
        self.assertEqual(rows["genesis-eden"]["metrics"]["old_candidate_correct"],35)
        policy=json.loads((here/"genesis-champion.json").read_text())
        self.assertEqual(policy["champion"]["version"],"V23")
        self.assertEqual(policy["independent_audits"][-1]["decision"],"retain-V23")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([here/f"cycle-v{v}.json" for v in range(34,49)],tmp),{"snapshots":15,"observations":200,"unique_records":130})
