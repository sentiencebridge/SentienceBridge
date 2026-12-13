import unittest
import torch
from model import Genesis, Config

class TestGenesis(unittest.TestCase):
    def test_shapes_and_gradients(self):
        torch.manual_seed(7)
        m = Genesis(Config(context=16, layers=2, heads=2, width=32, dropout=0))
        x = torch.randint(0, 256, (2, 12))
        logits, loss = m(x, x)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(m.tokens.weight.grad)
    def test_context_guard(self):
        m = Genesis(Config(context=8, layers=1, heads=2, width=32))
        with self.assertRaises(ValueError):
            m(torch.zeros((1, 9), dtype=torch.long))

if __name__ == "__main__":
    unittest.main()
