"""Check a genuine parameter update and autoregressive causal isolation."""
import unittest
import torch
from model import Config, Genesis

class TestLearning(unittest.TestCase):
    def test_optimizer_changes_weights(self):
        torch.manual_seed(42)
        model = Genesis(Config(context=12, layers=1, heads=2, width=32, dropout=0))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        sequence = torch.tensor([[72, 101, 108, 108, 111, 32, 119, 111]], dtype=torch.long)
        before = model.tokens.weight.detach().clone()
        _, loss = model(sequence[:, :-1], sequence[:, 1:])
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.tokens.weight))
    def test_future_token_cannot_change_past_logits(self):
        torch.manual_seed(42)
        model = Genesis(Config(context=12, layers=1, heads=2, width=32, dropout=0))
        model.eval()
        a = torch.tensor([[65, 66, 67, 68]], dtype=torch.long)
        b = torch.tensor([[65, 66, 67, 90]], dtype=torch.long)
        with torch.no_grad():
            left, _ = model(a)
            right, _ = model(b)
        self.assertTrue(torch.allclose(left[:, :3], right[:, :3], atol=1e-5))

if __name__ == "__main__":
    unittest.main()
