import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle71Test(unittest.TestCase):
    def test_reviewed_positive_and_negative_evidence(self):
        from mlflow.tracking import MlflowClient
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v71.json').read_text()))
        by={r['track']:r['metrics'] for r in rows}
        self.assertEqual(len(by),15)
        g,k,i=by['genesis-eden'],by['kronos'],by['integrated-reasoning']
        self.assertEqual(g['curriculum_paraphrase_exact'],207)
        self.assertEqual(g['curriculum_memory_noise'],141)
        self.assertLess(g['curriculum_surface_exact'],g['control_surface_exact'])
        self.assertEqual(g['hybrid_memory'],109)
        self.assertEqual(g['promotion'],0)
        self.assertEqual(k['augmented_exact'],183)
        self.assertEqual(k['control_exact'],93)
        self.assertTrue(all(k[f'seed{j}_augmented']>k[f'seed{j}_control'] for j in (1,2,3)))
        self.assertEqual(k['authorized_actions'],0)
        self.assertEqual(i['strict_agreement_certificate'],0)
        self.assertEqual(by['prometheus']['stable_errors'],1)
        self.assertGreater(by['omega']['length_guarded_brier'],by['omega']['best_brier'])
        self.assertEqual(by['athena']['live_server_test'],0)
        self.assertEqual(by['ashgrove']['learned_npc_reflection'],0)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),15)
            self.assertEqual(ids,import_snapshot(rows,tmp))
            client=MlflowClient(tracking_uri='sqlite:///'+(Path(tmp)/'mlflow.db').as_posix())
            self.assertEqual(client.get_run(ids[0]).data.metrics['curriculum_paraphrase_exact'],207)
            self.assertEqual(client.get_run(ids[0]).data.metrics['ci_success'],1)
