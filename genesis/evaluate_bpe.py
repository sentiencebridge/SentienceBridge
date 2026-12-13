"""Evaluate BPE Genesis by exact token log likelihood and normalized bits per UTF-8 byte.

The first N validation tokens are scored in nonoverlapping context windows.
The denominator is the exact UTF-8 byte length of the same decoded tokens.
This is an approximate comparison to raw-byte models because token-boundary
conditioning and the first-token treatment differ.
"""
import argparse,hashlib,json,math
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config,Genesis

@torch.no_grad()
def evaluate(model,ids,tokenizer,max_tokens=8192):
    if max_tokens < 2:raise ValueError("max_tokens must be >= 2")
    model.eval()
    context=model.config.context
    n=min(len(ids)-1,max_tokens)
    if n<=0:raise ValueError("validation too short")
    total_nll=0.0
    for offset in range(0,n,context):
        length=min(context,n-offset)
        x=torch.tensor([ids[offset:offset+length]],dtype=torch.long)
        y=torch.tensor([ids[offset+1:offset+length+1]],dtype=torch.long)
        logits,_=model(x)
        total_nll+=torch.nn.functional.cross_entropy(
            logits.reshape(-1,logits.size(-1)),y.reshape(-1),reduction="sum").item()
    # Byte count of the decoded target token sequence, not all validation bytes.
    # Byte-level BPE decoding of fragments can omit leading-space semantics;
    # count via prefix difference to preserve tokenizer reconstruction.
    prefix=tokenizer.decode(ids[:1])
    decoded=tokenizer.decode(ids[:n+1])
    byte_count=len(decoded.encode("utf-8"))-len(prefix.encode("utf-8"))
    if byte_count<=0:raise ValueError("no bytes evaluated")
    return {"nats_per_token":total_nll/n,"bits_per_byte":total_nll/math.log(2)/byte_count,
            "evaluated_tokens":n,"evaluated_bytes":byte_count,"context":context,
            "note":"nonoverlapping token windows; tokenizer-decoded target byte count; not identical conditioning to byte baseline"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--tokenizer",required=True)
    p.add_argument("--validation-ids",required=True)
    p.add_argument("--validation",required=True)
    p.add_argument("--max-tokens",type=int,default=8192)
    p.add_argument("--out")
    a=p.parse_args()
    tok=Tokenizer.from_file(a.tokenizer)
    ids=json.loads(Path(a.validation_ids).read_text())
    ckpt=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    model=Genesis(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    result=evaluate(model,ids,tok,a.max_tokens)
    result["validation_sha256"]=hashlib.sha256(Path(a.validation).read_bytes()).hexdigest()
    result["checkpoint_steps"]=ckpt.get("steps")
    out=json.dumps(result,indent=2)
    print(out)
    if a.out:Path(a.out).write_text(out+"\n")
if __name__=="__main__":main()
