import json
import tempfile
import unittest
from pathlib import Path
from cycle_evidence import import_snapshot, validate_snapshot, compare

class CycleTest(unittest.TestCase):
    def test_actual_snapshot(self):
        from mlflow.tracking import MlflowClient
        rows=json.loads((Path(__file__).parent/"cycle-v34.json").read_text())
        self.assertEqual(len(validate_snapshot(rows)),13)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),13)
            self.assertEqual(import_snapshot(rows,tmp),ids)
            client=MlflowClient(tracking_uri="sqlite:///"+(Path(tmp)/"mlflow.db").as_posix())
            self.assertEqual(client.get_run(ids[0]).data.metrics["seed_11503_new_correct"],8)
            self.assertEqual(client.get_run(ids[0]).data.tags["sb.source_run"],"49201002079")
            self.assertEqual(client.get_run(ids[0]).data.tags["sb.evidence_kind"],"ci_review_not_comparable_benchmark")
        with self.assertRaises(ValueError):validate_snapshot(rows[:-1])

    def test_regression(self):
        a=dict(track="genesis-eden",version="V1",commit="a"*40,benchmark_sha256="b"*64,seed=3,metrics={"accuracy":.8,"loss":.3})
        b=dict(a,version="V2",commit="c"*40,metrics={"accuracy":.9,"loss":.4})
        rules={"accuracy":("max",.01),"loss":("min",.02)}
        self.assertTrue(compare(a,b,rules)["regression"])
        self.assertFalse(compare(a,b,{"accuracy":("max",.01)})["regression"])
        with self.assertRaises(ValueError):compare(a,dict(b,seed=4),rules)
        with self.assertRaises(ValueError):compare(a,dict(b,benchmark_sha256="d"*64),rules)
        with self.assertRaises(ValueError):compare(a,b,{"unknown":("max",0)})
