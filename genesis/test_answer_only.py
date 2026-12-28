"""Regression checks for Genesis answer-only supervision."""
import unittest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from answer_only import answer_only_labels, sample_answer_batch

class AnswerOnlyTests(unittest.TestCase):
    def test_question_is_masked_and_answer_supervised(self):
        text = "Human: What is your name?\nGenesis: My name is Genesis.\n<end>\n"
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator([text], trainer=trainers.BpeTrainer(
            vocab_size=300, special_tokens=["[UNK]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        ids, labels = answer_only_labels(text, tok)
        offsets = tok.encode(text).offsets
        answer_start = text.index("My name is Genesis.")
        self.assertTrue(all(label == -100 for label, (s, e) in zip(labels, offsets)
                            if e <= answer_start))
        self.assertGreater(sum(label != -100 for label in labels), 0)
        x, y = sample_answer_batch(ids, labels, min(16, len(ids)-1), 4)
        self.assertEqual(x.shape, y.shape)
        self.assertTrue((y != -100).any())

    def test_no_answers_rejected(self):
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        with self.assertRaises(ValueError):
            answer_only_labels("Human: Hi.", tok)

if __name__ == "__main__":
    unittest.main()
