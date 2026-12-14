import tempfile
import unittest
from pathlib import Path
from core_question_metrics import records,ingest
class QuestionMetricsTest(unittest.TestCase):
    def test_validation(self):
        rows=[dict(seed=s,entities=e,split=p,exact=n,count_exact=n//2,same_exact=n//2,n=n,masked_exact=n//2,changed_answer=n//2,changed_n=n//2,benchmark_sha256="a"*64) for s in (1472101,1472102) for e in (4,6,7) for p,n in (("seen",1800),("held",1440))]
        self.assertEqual(len(records(rows,"b"*40)),2)
        rows[0]["exact"]=0
        with self.assertRaises(ValueError):records(rows,"b"*40)
    def test_verified_import(self):
        path=Path(__file__).parent/"neural-core-v21-reviewed.json"
        self.assertTrue(path.exists())
        with tempfile.TemporaryDirectory() as tmp:
            ids=ingest(path,tmp)
            self.assertEqual(len(set(ids)),2)
            self.assertEqual(ingest(path,tmp),ids)
            from mlflow.tracking import MlflowClient
            client=MlflowClient(tracking_uri="sqlite:///"+(Path(tmp)/"mlflow.db").as_posix())
            a,b=[client.get_run(r) for r in ids]
            self.assertEqual(a.data.params["seed"],"1472101")
            self.assertEqual(b.data.params["seed"],"1472102")
            self.assertEqual(a.data.tags["sb.commit"],"26def407023f377514ddf837e049d5d73daf61bb")
            self.assertEqual(sum(r.data.metrics[f"e{n}_held_exact"] for r in (a,b) for n in (4,6,7)),8605)
            self.assertEqual(sum(r.data.metrics[f"e{n}_held_n"] for r in (a,b) for n in (4,6,7)),8640)
