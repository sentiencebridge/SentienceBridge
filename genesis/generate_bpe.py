"""Generate a sample with the Genesis model and its original BPE tokenizer."""
import argparse
import torch
from tokenizers import Tokenizer
from model import Genesis,Config

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--tokenizer",required=True)
    p.add_argument("--prompt",default="Once upon a time")
    p.add_argument("--tokens",type=int,default=100)
    a=p.parse_args()
    if not 0<=a.tokens<=512:p.error("tokens must be 0..512")
    tok=Tokenizer.from_file(a.tokenizer)
    ckpt=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    model=Genesis(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    ids=tok.encode(a.prompt).ids
    if not ids:p.error("empty prompt")
    torch.manual_seed(42)
    output=model.generate(torch.tensor([ids]),steps=a.tokens)
    print(tok.decode(output[0].tolist()))
if __name__=="__main__":main()
