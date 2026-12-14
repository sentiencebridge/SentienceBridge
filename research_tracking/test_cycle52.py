import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle52Test(unittest.TestCase):
    def test_all_experimental_tracks_and_boundaries(self):
        p=Path(__file__).parent
        by={r["track"]:r["metrics"] for r in validate_snapshot(json.loads((p/"cycle-v52.json").read_text()))}
        self.assertEqual(len(by),15)
        g,k=by["genesis-eden"],by["kronos"]
        self.assertEqual(g["retention_after"],84)
        self.assertEqual(g["seeds_gate_passed"],1)
        self.assertEqual(g["promotion"],0)
        self.assertEqual(k["eden_correct"],512)
        self.assertEqual(k["shift_accepted"],346)
        self.assertEqual(k["shift_errors"],0)
        self.assertEqual(k["online_confirmed"],0)
        self.assertEqual(k["authorized_actions"],0)
        self.assertEqual(k["ingestion"],0)
        self.assertEqual(by["integrated-reasoning"]["confirmed"],0)
        self.assertEqual(by["prometheus"]["two_error_correct"],134)
        self.assertEqual(by["hestia"]["tests_passed"],23)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,53)],tmp),{"snapshots":19,"observations":259,"unique_records":164})
