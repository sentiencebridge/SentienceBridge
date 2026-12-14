import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
from coverage_history import summarize
class Cycle50Test(unittest.TestCase):
    def test_fifteen_tracks_and_boundaries(self):
        p=Path(__file__).parent
        rows=validate_snapshot(json.loads((p/"cycle-v50.json").read_text()))
        by={r["track"]:r["metrics"] for r in rows}
        self.assertEqual(len(rows),15)
        self.assertEqual(by["genesis-eden"]["interleaved_after"],26)
        self.assertEqual(by["genesis-eden"]["paired_after"],5)
        self.assertEqual(by["genesis-eden"]["promotion"],0)
        self.assertEqual(by["kronos"]["held_accepted"],125)
        self.assertEqual(by["kronos"]["held_errors"],0)
        self.assertLess(by["kronos"]["held_upper"],.075)
        self.assertEqual(by["kronos"]["old_online_confirmed"],0)
        self.assertEqual(by["kronos"]["strict_accepted"],0)
        self.assertEqual(by["hestia"]["ingestion_authorized"],0)
        self.assertEqual(json.loads((p/"genesis-champion.json").read_text())["champion"]["version"],"V23")
        paths=[p/f"cycle-v{v}.json" for v in range(34,51)]
        self.assertEqual(summarize(paths)["tracks"]["hestia"]["source_run_count"],1)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay(paths,tmp),{"snapshots":17,"observations":229,"unique_records":148})
