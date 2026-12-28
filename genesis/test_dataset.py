"""Offline tests for TinyStories split selection and provenance logic."""
import sys
import types
import unittest
from unittest.mock import patch
from prepare_tinystories import clean, collect

class TestDataset(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(clean("  Hello\r\nworld  "), "Hello\nworld")
    def test_reserve_validation_before_train(self):
        rows = {
            "validation": [{"text": "Shared"}, {"text": "Val only"}],
            "train": [{"text": "Shared"}, {"text": "Train only"}, {"text": "Train only"}, {"text": "Other"}],
        }
        fake = types.ModuleType("datasets")
        fake.load_dataset = lambda dataset, split, streaming: iter(rows[split])
        with patch.dict(sys.modules, {"datasets": fake}):
            validation, val_hashes = collect("validation", 2, set())
            train, train_hashes = collect("train", 2, val_hashes)
        self.assertEqual(validation, ["Shared", "Val only"])
        self.assertEqual(train, ["Train only", "Other"])
        self.assertFalse(train_hashes & val_hashes)

if __name__ == "__main__":
    unittest.main()
