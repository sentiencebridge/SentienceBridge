"""Train an original BPE tokenizer on the TRAIN split only, then encode both splits."""
import argparse
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True)
    p.add_argument("--validation",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--vocab",type=int,default=1024)
    a=p.parse_args()
    if a.vocab < 300: p.error("vocab must be >=300")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    train=Path(a.train).read_bytes();val=Path(a.validation).read_bytes()
    tokenizer=Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder=decoders.ByteLevel()
    tokenizer.train_from_iterator([train.decode("utf-8")],trainer=trainers.BpeTrainer(
        vocab_size=a.vocab,special_tokens=["[UNK]"],initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer.save(str(out/"tokenizer.json"))
    for name,raw in (("train",train),("validation",val)):
        ids=tokenizer.encode(raw.decode("utf-8")).ids
        (out/(name+"_ids.json")).write_text(json.dumps(ids))
        assert tokenizer.decode(ids)==raw.decode("utf-8"), "Tokenizer must round-trip exactly"
    (out/"tokenizer_manifest.json").write_text(json.dumps({
        "training_sha256":hashlib.sha256(train).hexdigest(),
        "validation_sha256":hashlib.sha256(val).hexdigest(),
        "vocab_size":tokenizer.get_vocab_size(),
        "training_only":True,
        "validation_used_to_fit":False
    },indent=2)+"\n")
    print((out/"tokenizer_manifest.json").read_text())

if __name__=="__main__":main()
