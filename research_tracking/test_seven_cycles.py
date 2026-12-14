import json
import tempfile
import unittest
from pathlib import Path
from replay_history import replay
from coverage_history import summarize
from paired_metrics import paired_counts
class SevenCycleTest(unittest.TestCase):
    def test_replay_seven(self):
        here=Path(__file__).parent
        paths=[here/f"cycle-v{v}.json" for v in range(34,41)]
        self.assertEqual(summarize(paths)["tracks"]["neural-core"]["latest"]["version"],"V20")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay(paths,tmp),{"snapshots":7,"observations":91,"unique_records":80})
    def test_reviewed_question_comparison(self):
        rows=json.loads((Path(__file__).parent/"cycle-v40.json").read_text())
        row=next(r for r in rows if r["track"]=="neural-core")
        result=paired_counts(row,"conditioned_exact","blind_exact","answer_n")
        self.assertAlmostEqual(result["difference_pp"],100*538/1080)
        self.assertEqual(row["metrics"]["conditioned_count_exact"]+row["metrics"]["conditioned_same_exact"],row["metrics"]["conditioned_exact"])
