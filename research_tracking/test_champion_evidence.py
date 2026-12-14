import json
import unittest
import tempfile
from pathlib import Path
from replay_history import replay

class ChampionEvidenceTest(unittest.TestCase):
    def test_negative_record_and_history(self):
        here=Path(__file__).parent
        p=json.loads((here/"genesis-champion.json").read_text())
        champion=p["champion"]
        row=next(r for r in json.loads((here/"cycle-v43.json").read_text()) if r["track"]=="genesis-eden")
        self.assertEqual(row["source_run"],next(r["source_run"] for r in p["rejected"] if r["version"]=="V26"))
        self.assertLess(row["metrics"]["new_correct"],champion["new_correct"])
        self.assertEqual(row["metrics"]["retention_correct"],champion["retention_correct"])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([here/f"cycle-v{v}.json" for v in range(34,44)],tmp),{"snapshots":10,"observations":130,"unique_records":86})
