import tempfile
import unittest
from pathlib import Path
from replay_history import replay
class HandoffTest(unittest.TestCase):
    def test_eight_cycles(self):
        here=Path(__file__).parent
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay([here/f"cycle-v{v}.json" for v in range(34,42)],tmp),{"snapshots":8,"observations":104,"unique_records":83})
