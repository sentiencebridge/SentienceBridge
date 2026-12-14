import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle72Test(unittest.TestCase):
    def test_reviewed_evidence(self):
        from mlflow.tracking import MlflowClient
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v72.json').read_text()))
        by={r['track']:r['metrics'] for r in rows}
        self.assertEqual(len(by),15)
        g,k,i=by['genesis-eden'],by['kronos'],by['integrated-reasoning']
        self.assertEqual(g['candidate_paraphrase'],g['control_paraphrase'])
        self.assertLess(g['candidate_held_memory'],g['control_held_memory'])
        self.assertEqual(g['hybrid_memory'],109)
        self.assertEqual(g['promotion'],0)
        self.assertEqual(k['attention_exact'],255)
        self.assertEqual(k['length4_exact']+k['length5_exact'],0)
        self.assertEqual(k['authorized_actions'],0)
        self.assertEqual(i['fixed_policy_certificate'],0)
        self.assertEqual(by['athena']['live_server_test'],0)
        self.assertEqual(by['ashgrove']['learned_topic_exact'],9)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),15)
            self.assertEqual(ids,import_snapshot(rows,tmp))
            client=MlflowClient(tracking_uri='sqlite:///'+(Path(tmp)/'mlflow.db').as_posix())
            self.assertEqual(client.get_run(ids[0]).data.metrics['candidate_paraphrase'],254)
