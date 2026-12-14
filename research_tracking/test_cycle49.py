import json, tempfile, unittest
from pathlib import Path
from replay_history import replay
class Cycle49Test(unittest.TestCase):
    def test_candidate_tradeoffs_and_application_boundary(self):
        here=Path(__file__).parent
        rows={r["track"]:r for r in json.loads((here/"cycle-v49.json").read_text())}
        self.assertEqual(len(rows),14)
        g=rows["genesis-eden"]["metrics"];k=rows["kronos"]["metrics"];i=rows["integrated-reasoning"]["metrics"]
        self.assertEqual(g["multi_candidate_correct"],35)
        self.assertLess(g["new_correct"],15)
        self.assertEqual(k["ashgrove_authorized_actions"],0)
        self.assertEqual(k["strict_accepted"],0)
        self.assertGreater(i["fixed_held_risk"],.075)
        self.assertEqual(json.loads((here/"genesis-champion.json").read_text())["champion"]["version"],"V23")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([here/f"cycle-v{v}.json" for v in range(34,50)],tmp),{"snapshots":16,"observations":214,"unique_records":144})
