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
        if not path.exists():self.skipTest("verified V21 source not yet available")
        with tempfile.TemporaryDirectory() as tmp:
            ids=ingest(path,tmp)
            self.assertEqual(len(set(ids)),2)
            self.assertEqual(ingest(path,tmp),ids)
