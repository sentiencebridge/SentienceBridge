import tempfile
import unittest
from pathlib import Path

from track import TRACKS, track, validate


def sample():
    return {"track": "genesis-eden", "version": "V1", "commit": "a"*40,
            "benchmark_sha256": "b"*64, "seed": 42,
            "metrics": {"accuracy": 0.75}}


class TrackingTest(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(len(TRACKS), 14)
        for name in TRACKS:
            self.assertEqual(validate(dict(sample(), track=name))["track"], name)
        for record in (dict(sample(), private_text="blocked"),
                       dict(sample(), metrics={"accuracy": float("nan")}),
                       dict(sample(), metrics={"accuracy": True}),
                       dict(sample(), track="unknown")):
            with self.assertRaises(ValueError):
                validate(record)

    def test_roundtrip(self):
        from mlflow.tracking import MlflowClient
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            first = track(sample(), root)
            second = track(dict(sample(), version="V2", metrics={"accuracy": 0.8}), root)
            client = MlflowClient(tracking_uri="sqlite:///" + (root/"mlflow.db").as_posix())
            a, b = client.get_run(first), client.get_run(second)
            self.assertNotEqual(first, second)
            self.assertEqual(a.info.status, "FINISHED")
            self.assertEqual(a.data.params["seed"], "42")
            self.assertEqual(a.data.tags["sb.commit"], "a"*40)
            self.assertEqual(a.data.tags["sb.benchmark_sha256"], b.data.tags["sb.benchmark_sha256"])
            self.assertAlmostEqual(a.data.metrics["accuracy"], .75)
            self.assertAlmostEqual(b.data.metrics["accuracy"], .8)


if __name__ == "__main__":
    unittest.main()
