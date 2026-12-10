"""Train original Genesis transformer with a tokenizer fitted only on training text."""
import argparse,json,math,random
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Genesis,Config

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",required=True)
    p.add_argument("--steps",type=int,default=700)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if min(a.steps,a.batch,a.context)<1:p.error("positive training arguments required")
    random.seed(42);torch.manual_seed(42)
    d=Path(a.data_dir)
    tok=Tokenizer.from_file(str(d/"tokenizer.json"))
    train=torch.tensor(json.loads((d/"train_ids.json").read_text()),dtype=torch.long)
    val=torch.tensor(json.loads((d/"validation_ids.json").read_text()),dtype=torch.long)
    if min(len(train),len(val))<=a.context:p.error("Tokenized dataset shorter than context")
    cfg=Config(vocab_size=tok.get_vocab_size(),context=a.context)
    model=Genesis(cfg);opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    def batch(data):
        starts=torch.randint(0,len(data)-a.context,(a.batch,))
        x=torch.stack([data[i:i+a.context] for i in starts])
        y=torch.stack([data[i+1:i+a.context+1] for i in starts])
        return x,y
    @torch.no_grad()
    def validate():
        model.eval();losses=[]
        for i in range(0,len(val)-a.context,a.context):
            x=val[i:i+a.context].unsqueeze(0)
            y=val[i+1:i+a.context+1].unsqueeze(0)
            losses.append(model(x,y)[1].item())
        model.train()
        return sum(losses)/len(losses)
    initial=validate()
    for step in range(1,a.steps+1):
        x,y=batch(train);_,loss=model(x,y)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%100==0:print(json.dumps({"step":step,"train_loss":round(loss.item(),4)}),flush=True)
    final=validate()
    result={"initial_val_loss":round(initial,4),"final_val_loss":round(final,4),
            "vocab_size":cfg.vocab_size,"parameters":sum(p.numel() for p in model.parameters()),
            "validation_token_count":len(val),"validation_bytes":len((d/"validation.txt").read_bytes()),
            "approx_bits_per_byte":final*len(val)/len((d/"validation.txt").read_bytes())/math.log(2),
            "note":"approximate BPE bits/byte uses token mean loss and full validation byte count; not directly identical to byte-window evaluation"}
    print(json.dumps(result),flush=True)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"config":vars(cfg),"steps":a.steps},out)
    (out.parent/"bpe_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
