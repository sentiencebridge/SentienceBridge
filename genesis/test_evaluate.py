"""Unit tests for deterministic held-out evaluation."""
import unittest
import torch
from model import Config, Genesis
from evaluate import evaluate

class TestEvaluation(unittest.TestCase):
    def test_repeatable_and_finite(self):
        torch.manual_seed(7)
        model = Genesis(Config(context=8, layers=1, heads=2, width=16, dropout=0.1))
        data = torch.arange(0, 80, dtype=torch.long)
        a = evaluate(model, data, context=8, batch_size=2, max_windows=4)
        b = evaluate(model, data, context=8, batch_size=3, max_windows=4)
        self.assertAlmostEqual(a["nats_per_byte"], b["nats_per_byte"], places=5)
        self.assertEqual(a["evaluated_bytes"], 32)
        self.assertGreater(a["bits_per_byte"], 0)
    def test_short_data_rejected(self):
        model = Genesis(Config(context=8, layers=1, heads=2, width=16))
        with self.assertRaises(ValueError):
            evaluate(model, torch.arange(8), context=8)

if __name__ == "__main__":
    unittest.main()
