import json
import tempfile
import unittest
from pathlib import Path
from replay_history import replay
from coverage_history import summarize

class CoverageTest(unittest.TestCase):
    def test_five_cycles(self):
        here=Path(__file__).parent
        paths=[here/f"cycle-v{v}.json" for v in (34,35,36,37,38)]
        r=summarize(paths)
        self.assertEqual(r["cycles"],5)
        self.assertEqual(len(r["tracks"]),13)
        self.assertEqual(r["tracks"]["neural-core"]["latest"]["version"],"V18")
        self.assertEqual(r["tracks"]["neural-core"]["latest"]["source_run"],49207539638)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(replay(paths,tmp),{"snapshots":5,"observations":65,"unique_records":54})
    def test_conflicting_source_rejected(self):
        here=Path(__file__).parent
        old=here/"cycle-v38.json"
        rows=json.loads(old.read_text())
        rows[0]["commit"]="f"*40
        with tempfile.TemporaryDirectory() as tmp:
            bad=Path(tmp)/"bad.json"
            bad.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError,"conflicting source run identity"):
                summarize([old,bad])
