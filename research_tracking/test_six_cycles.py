import json
import tempfile
import unittest
from pathlib import Path
from replay_history import replay
from coverage_history import summarize
from paired_metrics import paired_counts
class SixCycleTest(unittest.TestCase):
    def test_replay_six(self):
        here=Path(__file__).parent
        paths=[here/f"cycle-v{v}.json" for v in range(34,40)]
        self.assertEqual(summarize(paths)["tracks"]["neural-core"]["latest"]["version"],"V19")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay(paths,tmp),{"snapshots":6,"observations":78,"unique_records":67})
    def test_paired_counts(self):
        row={"metrics":{"candidate":540,"control":506,"n":540}}
        self.assertAlmostEqual(paired_counts(row,"candidate","control","n")["difference_pp"],100*34/540)
        row["metrics"]["control"]=541
        with self.assertRaises(ValueError):paired_counts(row,"candidate","control","n")
