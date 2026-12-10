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
    val_text=(d/"validation.txt").read_text()
    val_ids,val_labels=answer_only_labels(val_text,tok)
    if val_ids!=json.loads((d/"validation_ids.json").read_text()):
        raise ValueError("Validation tokenizer IDs differ from prepared corpus")
    if len(val_ids)<=a.context:raise ValueError("Validation shorter than context")
    eligible=[i for i in range(len(ids)-a.context)
              if any(v!=-100 for v in labels[i+1:i+a.context+1])]
    if not eligible:raise ValueError("No supervised training windows")
    cfg=Config(vocab_size=tok.get_vocab_size(),context=a.context)
    model=Genesis(cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    def validate():
        model.eval()
        total=0.0;count=0
        with torch.no_grad():
            for i in range(0,len(val_ids)-1,a.context):
                length=min(a.context,len(val_ids)-1-i)
                x=torch.tensor([val_ids[i:i+length]])
                y=torch.tensor(val_labels[i+1:i+length+1])
                n=int((y!=-100).sum())
                if not n:continue
                logits,_=model(x)
                total+=torch.nn.functional.cross_entropy(
                    logits.reshape(-1,logits.size(-1)),y,
                    ignore_index=-100,reduction="sum").item()
                count+=n
        model.train()
        if not count:raise ValueError("No held-out answer targets")
        return total/count,count
    initial,count=validate()
    # Sample only windows containing answer tokens.
    for step in range(1,a.steps+1):
        starts=[eligible[j] for j in torch.randint(len(eligible),(a.batch,)).tolist()]
        x=torch.tensor([ids[i:i+a.context] for i in starts])
        y=torch.tensor([labels[i+1:i+a.context+1] for i in starts])
        _,loss=model(x,y)
        if not torch.isfinite(loss):raise ValueError("Nonfinite answer-only loss")
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%25==0 or step==1:
            print(json.dumps({"step":step,"answer_only_train_loss":round(loss.item(),4),
                              "supervised_tokens":int((y!=-100).sum())}),flush=True)
    final,_=validate()
    metrics={"initial_answer_val_loss":initial,"final_answer_val_loss":final,
             "heldout_answer_tokens":count,"steps":a.steps,"objective":"answer_only"}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    (out.parent/"answer_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)
    torch.save({"model":model.state_dict(),"config":vars(cfg),"steps":a.steps,
                "objective":"answer_only","training_sha256":hashlib.sha256(text.encode()).hexdigest()},out)
    print("Saved answer-only checkpoint:",out,flush=True)

if __name__=="__main__":main()
