import json
import tempfile
import unittest
from pathlib import Path
from cycle_evidence import import_snapshot

class HistoryTest(unittest.TestCase):
    def test_two_cycles(self):
        from mlflow.tracking import MlflowClient
        here=Path(__file__).parent
        a=json.loads((here/"cycle-v34.json").read_text())
        b=json.loads((here/"cycle-v35.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            first=import_snapshot(a,tmp)
            second=import_snapshot(b,tmp)
            self.assertEqual(len(set(first+second)),16)
            self.assertEqual(import_snapshot(b,tmp),second)
            client=MlflowClient(tracking_uri="sqlite:///"+(Path(tmp)/"mlflow.db").as_posix())
            self.assertEqual(client.get_run(second[0]).data.metrics["seed_11504_new_correct"],8)
            self.assertEqual(client.get_run(second[1]).data.metrics["adaptive_unfamiliar_correct"],7)
            self.assertEqual(client.get_run(first[0]).data.tags["sb.version"],"V17")
