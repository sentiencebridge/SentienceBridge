import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle70Test(unittest.TestCase):
    def test_reviewed_positive_and_negative_evidence(self):
        from mlflow.tracking import MlflowClient
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v70.json').read_text()))
        by={r['track']:r['metrics'] for r in rows}
        self.assertEqual(len(by),15)
        g,k,i=by['genesis-eden'],by['kronos'],by['integrated-reasoning']
        self.assertEqual(g['curriculum_surface_exact'],126)
        self.assertGreater(g['curriculum_surface_exact'],g['control_surface_exact'])
        self.assertEqual(g['hybrid_memory'],109)
        self.assertEqual(g['promotion'],0)
        self.assertEqual(k['pairwise_exact'],159)
        self.assertLess(k['seed3_pairwise_exact'],k['seed3_control_exact'])
        self.assertEqual(k['authorized_actions'],0)
        self.assertEqual(i['agreement_certificate'],0)
        self.assertGreater(by['omega']['sparse_guarded_brier'],by['omega']['best_brier'])
        self.assertEqual(by['athena']['live_server_test'],0)
        self.assertEqual(by['ashgrove']['browser_playtest_pass'],1)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),15)
            self.assertEqual(ids,import_snapshot(rows,tmp))
            client=MlflowClient(tracking_uri='sqlite:///'+(Path(tmp)/'mlflow.db').as_posix())
            self.assertEqual(client.get_run(ids[0]).data.metrics['curriculum_surface_exact'],126)
            self.assertEqual(client.get_run(ids[0]).data.metrics['ci_success'],1)
