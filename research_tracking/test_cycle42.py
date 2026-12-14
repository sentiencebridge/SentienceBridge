import json
import tempfile
import unittest
from pathlib import Path
from replay_history import replay

class Cycle42Test(unittest.TestCase):
    def test_nine_cycles_and_carried_forward(self):
        here=Path(__file__).parent
        previous={r["track"]:r for r in json.loads((here/"cycle-v41.json").read_text())}
        current={r["track"]:r for r in json.loads((here/"cycle-v42.json").read_text())}
        self.assertEqual(set(previous),set(current))
        self.assertEqual([k for k in current if current[k]!=previous[k]],["neural-core"])
        m=current["neural-core"]["metrics"]
        self.assertEqual(m["known_exact"],m["seed_1472101_known_exact"]+m["seed_1472102_known_exact"])
        self.assertEqual(m["unseen_exact"],m["seed_1472101_unseen_exact"]+m["seed_1472102_unseen_exact"])
        self.assertEqual(m["unseen_guard_accepted"],0)
        self.assertEqual(m["unsupported_guard_accepted"],0)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([here/f"cycle-v{v}.json" for v in range(34,43)],tmp),
                             {"snapshots":9,"observations":117,"unique_records":84})
