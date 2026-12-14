import json,tempfile,unittest
from pathlib import Path
from cycle_evidence import validate_snapshot,import_snapshot
class Cycle68Test(unittest.TestCase):
    def test_evidence_and_batch_roundtrip(self):
        from mlflow.tracking import MlflowClient
        rows=validate_snapshot(json.loads((Path(__file__).parent/'cycle-v68.json').read_text()))
        by={r['track']:r['metrics'] for r in rows}
        self.assertEqual(len(by),15)
        g,k,i=by['genesis-eden'],by['kronos'],by['integrated-reasoning']
        self.assertEqual(g['curriculum_exact'],190)
        self.assertEqual(g['held_surface_exact'],7)
        self.assertEqual(g['promotion'],0)
        self.assertEqual(k['language_roles_exact'],720)
        self.assertEqual(k['authorized_actions'],0)
        self.assertEqual(i['stream_certificate'],0)
        self.assertEqual(by['athena']['live_server_test'],0)
        self.assertEqual(by['ashgrove']['browser_playtest_pass'],1)
        with tempfile.TemporaryDirectory() as tmp:
            ids=import_snapshot(rows,tmp)
            self.assertEqual(len(set(ids)),15)
            self.assertEqual(ids,import_snapshot(rows,tmp))
            client=MlflowClient(tracking_uri='sqlite:///'+(Path(tmp)/'mlflow.db').as_posix())
            self.assertEqual(client.get_run(ids[0]).data.metrics['curriculum_exact'],190)
            self.assertEqual(client.get_run(ids[0]).data.metrics['ci_success'],1)
