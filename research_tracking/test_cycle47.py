import json
import tempfile
import unittest
from pathlib import Path
from replay_history import replay
from coverage_history import summarize
class Cycle47Test(unittest.TestCase):
    def test_history_preserves_failure_and_repair(self):
        here=Path(__file__).parent
        p=[here/f"cycle-v{v}.json" for v in range(34,48)]
        before={r["track"]:r for r in json.loads(p[-2].read_text())}
        after={r["track"]:r for r in json.loads(p[-1].read_text())}
        self.assertEqual(before["kronos"]["conclusion"],"failure")
        self.assertEqual(after["kronos"]["conclusion"],"success")
        self.assertEqual(after["kronos"]["metrics"]["strict_accepted"],0)
        self.assertEqual([k for k in before if before[k]!=after[k]],["kronos"])
        policy=json.loads((here/"genesis-champion.json").read_text())
        self.assertEqual(policy["champion"]["version"],"V23")
        self.assertEqual(policy["candidates"][0]["status"],"independent-validation-required")
        with tempfile.TemporaryDirectory() as tmp:
            result=replay(p,tmp)
            self.assertEqual(result,{"snapshots":14,"observations":186,"unique_records":116})
            self.assertEqual(summarize(p)["tracks"]["kronos"]["source_run_count"],4)
