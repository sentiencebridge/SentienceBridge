"""Train Genesis on assistant answers only; user prompts are context, not loss targets."""
import argparse, json, random
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config, Genesis
from answer_only import answer_only_labels, sample_answer_batch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",required=True)
    p.add_argument("--steps",type=int,default=200)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if min(a.steps,a.batch,a.context)<1:p.error("positive arguments required")
    random.seed(42);torch.manual_seed(42)
    d=Path(a.data_dir)
    tok=Tokenizer.from_file(str(d/"tokenizer.json"))
    train_ids,train_labels=answer_only_labels((d/"train.txt").read_text(),tok)
    val_ids,val_labels=answer_only_labels((d/"validation.txt").read_text(),tok)
    cfg=Config(vocab_size=tok.get_vocab_size(),context=a.context)
    model=Genesis(cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    @torch.no_grad()
    def validate():
        model.eval()
        losses=[]
        # Evaluate answer targets in fixed, disjoint windows, not random samples.
        for s in range(0,len(val_ids)-a.context,a.context):
            x=torch.tensor([val_ids[s:s+a.context]],dtype=torch.long)
            y=torch.tensor([val_labels[s+1:s+a.context+1]],dtype=torch.long)
            count=(y!=-100).sum().item()
            if count:
                logits,_=model(x)
                loss=torch.nn.functional.cross_entropy(logits.reshape(-1,cfg.vocab_size),
                    y.reshape(-1),ignore_index=-100,reduction="sum")
                losses.append((loss.item(),count))
        model.train()
        if not losses:raise ValueError("No held-out answer tokens")
        return sum(v for v,_ in losses)/sum(n for _,n in losses),sum(n for _,n in losses)
    initial,count=validate()
    for step in range(1,a.steps+1):
        x,y=sample_answer_batch(train_ids,train_labels,a.context,a.batch)
        logits,_=model(x)
        loss=torch.nn.functional.cross_entropy(logits.reshape(-1,cfg.vocab_size),
            y.reshape(-1),ignore_index=-100)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%50==0:print(json.dumps({"step":step,"answer_train_loss":round(loss.item(),4)}),flush=True)
    final,count=validate()
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"config":vars(cfg),"steps":a.steps,
                "training_objective":"answer_only","initial_val_loss":initial,
                "final_val_loss":final},out)
    metrics={"initial_answer_val_loss":initial,"final_answer_val_loss":final,
             "heldout_answer_tokens":count,"steps":a.steps,
             "note":"Answer-only heldout loss, not directly comparable to full-text training loss"}
    (out.parent/"answer_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)

if __name__=="__main__":main()
