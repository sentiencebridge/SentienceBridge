import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot
from replay_history import replay
class Cycle51Test(unittest.TestCase):
    def test_v33_mixed_gate_and_v44_pins(self):
        p=Path(__file__).parent
        rows=validate_snapshot(json.loads((p/"cycle-v51.json").read_text()))
        by={r["track"]:r["metrics"] for r in rows}
        self.assertEqual(len(rows),15)
        g=by["genesis-eden"];w=by["workbench"]
        self.assertEqual(g["seeds_gate_passed"],1)
        self.assertEqual(g["seeds_n"],2)
        self.assertEqual(g["promotion"],0)
        self.assertEqual(g["fresh_pair_after"],3)
        self.assertEqual(w["tests_passed"],1009)
        self.assertEqual(w["verified_runtime_pins"],14)
        self.assertEqual(w["authorized_actions"],0)
        self.assertEqual(w["hestia_ingestion"],0)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([p/f"cycle-v{v}.json" for v in range(34,52)],tmp),{"snapshots":18,"observations":244,"unique_records":150})
