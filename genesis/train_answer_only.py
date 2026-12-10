"""Genesis v4 answer-only supervised training, isolated from earlier experiments."""
import argparse, json, random, hashlib
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Genesis, Config
from answer_only import answer_only_labels, sample_answer_batch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",required=True)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if min(a.steps,a.batch,a.context)<1:p.error("positive arguments required")
    torch.manual_seed(42);random.seed(42)
    d=Path(a.data_dir)
    tok=Tokenizer.from_file(str(d/"tokenizer.json"))
    text=(d/"train.txt").read_text()
    ids,labels=answer_only_labels(text,tok)
    reference=json.loads((d/"train_ids.json").read_text())
    if ids!=reference:raise ValueError("Tokenizer IDs differ from prepared corpus")
    cfg=Config(vocab_size=tok.get_vocab_size(),context=a.context)
    model=Genesis(cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    # Sample windows containing supervised targets, not all-masked batches.
    for step in range(1,a.steps+1):
        x,y=sample_answer_batch(ids,labels,a.context,a.batch)
        _,loss=model(x,y)
        if not torch.isfinite(loss):raise ValueError("Nonfinite answer-only loss")
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%25==0 or step==1:
            print(json.dumps({"step":step,"answer_only_train_loss":round(loss.item(),4),
                              "supervised_tokens":int((y!=-100).sum())}),flush=True)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"config":vars(cfg),"steps":a.steps,
                "objective":"answer_only","training_sha256":hashlib.sha256(text.encode()).hexdigest()},out)
    print("Saved answer-only checkpoint:",out,flush=True)

if __name__=="__main__":main()
