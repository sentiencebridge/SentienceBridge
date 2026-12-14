import json
import unittest
import tempfile
from pathlib import Path
from cycle_evidence import validate_snapshot
from coverage_history import summarize
from replay_history import replay
class FourteenTrackTest(unittest.TestCase):
    def test_history_and_kronos(self):
        here=Path(__file__).parent
        old=json.loads((here/"cycle-v43.json").read_text())
        rows=json.loads((here/"cycle-v45.json").read_text())
        self.assertEqual(len(validate_snapshot(old)),13)
        self.assertEqual(len(validate_snapshot(rows)),14)
        with self.assertRaises(ValueError):
            validate_snapshot([r for r in rows if r["track"]!="ethos"])
        p=[here/f"cycle-v{v}.json" for v in range(34,46)]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay(p,tmp),{"snapshots":12,"observations":158,"unique_records":101})
            self.assertEqual(summarize(p)["tracks"]["kronos"]["source_run_count"],2)
        g=next(r for r in rows if r["track"]=="genesis-eden")
        self.assertEqual(g["metrics"]["fresh_candidate_correct"],28)
        self.assertLess(g["metrics"]["retention_correct"],15)
