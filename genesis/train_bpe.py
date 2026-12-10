"""Train original Genesis transformer with a tokenizer fitted only on training text."""
import argparse,hashlib,json,math,random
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
    p.add_argument("--resume",default=None)
    p.add_argument("--save-every",type=int,default=100)
    a=p.parse_args()
    if min(a.steps,a.batch,a.context,a.save_every)<1:p.error("positive training arguments required")
    random.seed(42);torch.manual_seed(42)
    d=Path(a.data_dir)
    tok=Tokenizer.from_file(str(d/"tokenizer.json"))
    train=torch.tensor(json.loads((d/"train_ids.json").read_text()),dtype=torch.long)
    val=torch.tensor(json.loads((d/"validation_ids.json").read_text()),dtype=torch.long)
    if min(len(train),len(val))<=a.context:p.error("Tokenized dataset shorter than context")
    cfg=Config(vocab_size=tok.get_vocab_size(),context=a.context)
    model=Genesis(cfg);opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    fingerprint=hashlib.sha256((d/"train_ids.json").read_bytes()+(d/"validation_ids.json").read_bytes()+(d/"tokenizer.json").read_bytes()).hexdigest()
    start=0
    if a.resume:
        ck=torch.load(a.resume,map_location="cpu",weights_only=True)
        if ck.get("config")!=vars(cfg) or ck.get("data_fingerprint")!=fingerprint or ck.get("batch")!=a.batch:
            raise ValueError("Checkpoint configuration or training data mismatch")
        if not all(k in ck for k in ("optimizer","torch_rng","python_rng","steps")):
            raise ValueError("Checkpoint lacks complete training state")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["torch_rng"])
        random.setstate(ck["python_rng"])
        start=ck["steps"]
        if a.steps<start:raise ValueError("Target steps less than checkpoint step")
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    def save(step):
        state={"model":model.state_dict(),"optimizer":opt.state_dict(),"config":vars(cfg),
               "steps":step,"batch":a.batch,"data_fingerprint":fingerprint,
               "torch_rng":torch.get_rng_state(),"python_rng":random.getstate()}
        tmp=out.with_name(out.name+".tmp")
        torch.save(state,tmp)
        tmp.replace(out)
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
    for step in range(start+1,a.steps+1):
        x,y=batch(train);_,loss=model(x,y)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%100==0:print(json.dumps({"step":step,"train_loss":round(loss.item(),4)}),flush=True)
        if step%a.save_every==0:save(step)
    final=validate()
    result={"initial_val_loss":round(initial,4),"final_val_loss":round(final,4),
            "vocab_size":cfg.vocab_size,"parameters":sum(p.numel() for p in model.parameters()),
            "validation_token_count":len(val),"validation_bytes":len((d/"validation.txt").read_bytes()),
            "approx_bits_per_byte":final*len(val)/len((d/"validation.txt").read_bytes())/math.log(2),
            "note":"approximate BPE bits/byte uses token mean loss and full validation byte count; not directly identical to byte-window evaluation"}
    print(json.dumps(result),flush=True)
    save(a.steps)
    (out.parent/"bpe_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
