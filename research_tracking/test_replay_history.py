import tempfile
import unittest
from pathlib import Path
from replay_history import replay

class ReplayTest(unittest.TestCase):
    def test_three_cycles(self):
        here=Path(__file__).parent
        paths=[here/f"cycle-v{v}.json" for v in (34,35,36)]
        with tempfile.TemporaryDirectory() as tmp:
            first=replay(paths,tmp)
            self.assertEqual(first,{"snapshots":3,"observations":39,"unique_records":28})
            self.assertEqual(replay(paths,tmp),first)
    def test_all_validated_before_write(self):
        here=Path(__file__).parent
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            invalid=root/"bad.json"
            invalid.write_text("[]")
            store=root/"store"
            with self.assertRaises(ValueError):
                replay([here/"cycle-v34.json",invalid],store)
            self.assertFalse(store.exists())
