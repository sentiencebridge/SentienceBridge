import tempfile
import unittest
import subprocess
import sys
import json
from pathlib import Path
from track import track
from import_report import normalize, backup

META = dict(version="V46", commit="a"*40, benchmark_sha256="b"*64, seed=3209)
ROOT = Path(__file__).resolve().parent


class ImportTest(unittest.TestCase):
    def test_genesis(self):
        report = {key: {"correct": 3, "total": 4, "results": ["private"], "categories": {}} for key in ("short","length","phrasing","two_objects")}
        result = normalize(report, format="genesis-v46", variant="control", phase="test", **META)
        self.assertEqual(len(result["metrics"]), 12)
        self.assertEqual(result["metrics"]["control_test_short_accuracy"], .75)
        self.assertNotIn("private", json.dumps(result))
        report["short"]["correct"] = 5
        with self.assertRaises(ValueError):
            normalize(report, format="genesis-v46", variant="control", phase="test", **META)

    def test_policy(self):
        report = {"overall":{"relational":{"correct":7,"total":8,"accuracy":.1}}, "example":"private"}
        result = normalize(report, format="relational-action-v1", variant="relational", phase="test", **META)
        self.assertEqual(result["metrics"]["relational_accuracy"], .875)
        self.assertNotIn("private", json.dumps(result))

    def test_persistence(self):
        from mlflow.tracking import MlflowClient
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            store=root/"store"
            record=normalize({"overall":{"relational":{"correct":7,"total":8}}}, format="relational-action-v1", variant="relational", phase="test", **META)
            f=root/"input.json"
            f.write_text(json.dumps(record))
            cmd=[sys.executable,str(ROOT/"track.py"),str(f),"--directory",str(store)]
            a=subprocess.check_output(cmd,text=True).strip()
            b=subprocess.check_output(cmd,text=True).strip()
            self.assertEqual(a,b)
            dest=backup(store,root/"copy.db")
            client=MlflowClient(tracking_uri="sqlite:///"+dest.as_posix())
            self.assertEqual(client.get_run(a).data.metrics["relational_accuracy"],.875)
            with self.assertRaises(ValueError):
                backup(store,dest)

if __name__=="__main__":
    unittest.main()
