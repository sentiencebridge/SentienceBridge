import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle69Test(unittest.TestCase):
    def test_reviewed_positive_and_negative_evidence(self):
        from mlflow.tracking import MlflowClient
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v69.json').read_text()))
        by={r['track']:r['metrics'] for r in rows}
        self.assertEqual(len(by),15)
        g,k,i=by['genesis-eden'],by['kronos'],by['integrated-reasoning']
        self.assertEqual(g['curriculum_exact'],219)
        self.assertLess(g['curriculum_lm_memory'],g['baseline_lm_memory'])
        self.assertEqual(g['hybrid_memory'],109)
        self.assertEqual(g['promotion'],0)
        self.assertEqual(k['pairwise_exact'],619)
        self.assertEqual(k['authorized_actions'],0)
        self.assertEqual(i['stream_certificate'],0)
        self.assertEqual(i['one_answer_certificate'],0)
        self.assertEqual(by['prometheus']['four_errors'],1)
        self.assertEqual(by['athena']['live_server_test'],0)
        self.assertEqual(by['ashgrove']['browser_playtest_pass'],1)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),15)
            self.assertEqual(ids,import_snapshot(rows,tmp))
            client=MlflowClient(tracking_uri='sqlite:///'+(Path(tmp)/'mlflow.db').as_posix())
            self.assertEqual(client.get_run(ids[0]).data.metrics['curriculum_exact'],219)
            self.assertEqual(client.get_run(ids[0]).data.metrics['ci_success'],1)
            idx=next(i for i,r in enumerate(rows) if r['track']=='omega')
            self.assertEqual(client.get_run(ids[idx]).data.metrics['ci_success'],int(rows[idx]['conclusion']=='success'))
