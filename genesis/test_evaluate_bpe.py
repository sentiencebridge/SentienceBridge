"""Unit checks for BPE evaluation math and deterministic scoring."""
import unittest
import torch
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
from evaluate_bpe import evaluate
from model import Config,Genesis

class TestBpeEvaluation(unittest.TestCase):
    def test_deterministic_and_finite(self):
        torch.manual_seed(7)
        tok=Tokenizer(models.BPE(unk_token="[UNK]"))
        tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder=decoders.ByteLevel()
        tok.train_from_iterator(["Once upon a time there was a little girl."]*3,
            trainer=trainers.BpeTrainer(vocab_size=300,special_tokens=["[UNK]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        ids=tok.encode("Once upon a time there was a little girl.").ids
        model=Genesis(Config(vocab_size=tok.get_vocab_size(),context=8,layers=1,heads=2,width=16,dropout=0))
        first=evaluate(model,ids,tok,max_tokens=16)
        second=evaluate(model,ids,tok,max_tokens=16)
        self.assertEqual(first,second)
        self.assertGreater(first["bits_per_byte"],0)
        self.assertGreater(first["evaluated_bytes"],0)
        self.assertGreater(first["evaluated_tokens"],0)

if __name__=="__main__":unittest.main()
