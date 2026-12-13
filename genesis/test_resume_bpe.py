"""Regression test: interrupted training must equal uninterrupted training."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

ROOT=Path(__file__).resolve().parent
def run(data,steps,out,resume=None):
    cmd=[sys.executable,str(ROOT/"train_bpe.py"),"--data-dir",str(data),
         "--steps",str(steps),"--batch","2","--context","8",
         "--save-every","2","--out",str(out)]
    if resume:cmd+=["--resume",str(resume)]
    subprocess.run(cmd,check=True,cwd=ROOT,capture_output=True,text=True)

def test_resume():
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        tok=Tokenizer(models.BPE(unk_token="[UNK]"))
        tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.train_from_iterator(["once upon a time a little girl went home."]*12,
            trainer=trainers.BpeTrainer(vocab_size=64,special_tokens=["[UNK]"]))
        tok.save(str(d/"tokenizer.json"))
        ids=tok.encode("once upon a time a little girl went home. "*10).ids
        (d/"train_ids.json").write_text(json.dumps(ids))
        (d/"validation_ids.json").write_text(json.dumps(ids[:60]))
        (d/"validation.txt").write_text("once upon a time")
        full=d/"full.pt";part=d/"part.pt"
        run(d,4,full)
        run(d,2,part)
        run(d,4,part,part)
        a=torch.load(full,weights_only=True)
        b=torch.load(part,weights_only=True)
        assert a["steps"]==b["steps"]==4
        for key in a["model"]:
            assert torch.equal(a["model"][key],b["model"][key]),key
        assert torch.equal(a["torch_rng"],b["torch_rng"])
        assert a["python_rng"]==b["python_rng"]

if __name__=="__main__":
    test_resume()
    print("Deterministic resume regression passed")
