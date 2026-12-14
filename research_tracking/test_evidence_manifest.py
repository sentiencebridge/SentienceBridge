import tempfile
import unittest
from pathlib import Path
from replay_history import replay
from evidence_manifest import manifest,verify

class ManifestTest(unittest.TestCase):
    def test_four_cycles(self):
        here=Path(__file__).parent
        paths=[here/f"cycle-v{v}.json" for v in (34,35,36,37)]
        expected=manifest(paths)
        self.assertTrue(verify(list(reversed(paths)),expected))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay(paths,tmp),{"snapshots":4,"observations":52,"unique_records":41})
    def test_tamper(self):
        here=Path(__file__).parent
        source=here/"cycle-v37.json"
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/source.name
            path.write_bytes(source.read_bytes()+b" ")
            with self.assertRaises(ValueError):
                verify([path],manifest([source]))
