"""V17 tokenizer comparison and language-first pretraining, no external model weights."""
import json, random, hashlib, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from model import Genesis, Config
from prepare_dialogue_v14 import curriculum

def main(oldroot,stories,out):
    oldroot,stories,out=map(Path,(oldroot,stories,out))
    out.mkdir(parents=True,exist_ok=True)
    train=(stories/'train.txt').read_text()
    validation=(stories/'validation.txt').read_text()
    groups=curriculum()
    dialogue=[r for g in groups[:3] for r in g]
    texts=[r['prompt']+' '+r['expected']+'\n<end>' for r in dialogue]
    old=Tokenizer.from_file(str(next(oldroot.rglob('tokenizer.json'))))
    tok=Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator([train]+texts,trainers.BpeTrainer(vocab_size=4096,min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=['<pad>','<unk>']))
    tok.save(str(out/'tokenizer.json'))
    def efficiency(t):
        ids=t.encode(validation).ids
        return dict(vocab=t.get_vocab_size(),tokens=len(ids),bytes_per_token=len(validation.encode())/len(ids))
    print(json.dumps(dict(old=efficiency(old),new=efficiency(tok))),flush=True)
    assert tok.decode(tok.encode('Human: Hello!\nGenesis:').ids)=='Human: Hello!\nGenesis:'
    ids={k:torch.tensor(tok.encode(t).ids) for k,t in [('train',train),('validation',validation)]}
    cfg=Config(vocab_size=tok.get_vocab_size(),context=256,layers=4,heads=4,width=128)
    torch.manual_seed(42)
    m=Genesis(cfg)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
    def batch(split,rng):
        v=ids[split]; starts=[rng.randrange(len(v)-128) for _ in range(8)]
        return torch.stack([v[i:i+128] for i in starts]),torch.stack([v[i+1:i+129] for i in starts])
    @torch.no_grad()
    def evaluate():
        m.eval();rng=random.Random(190);losses=[]
        for _ in range(30):
            _,loss=m(*batch('validation',rng));losses.append(loss.item())
        return sum(losses)/len(losses)
    def save(step):
        torch.save(dict(model=m.state_dict(),config=vars(cfg),steps=step),out/'checkpoint.pt')
    rng=random.Random(42)
    print(json.dumps(dict(step=0,validation_loss=evaluate(),parameters=sum(p.numel() for p in m.parameters()))),flush=True)
    for step in range(1,2001):
        m.train();_,loss=m(*batch('train',rng))
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%500==0:
            print(json.dumps(dict(step=step,loss=loss.item(),validation_loss=evaluate())),flush=True)
            save(step)
    torch.manual_seed(1701)
    samples=[]
    for prompt in ['Once upon a time','One day, a little girl','The sun was shining']:
        x=torch.tensor([tok.encode(prompt).ids])
        generated=m.generate(x,steps=80,temperature=.8)[0].tolist()
        samples.append(dict(prompt=prompt,actual=tok.decode(generated)))
    (out/'samples.json').write_text(json.dumps(samples,indent=2))
    print(json.dumps(dict(samples=samples)),flush=True)
    (out/'metrics.json').write_text(json.dumps(dict(old=efficiency(old),new=efficiency(tok),validation_loss=evaluate(),validation_bits_per_byte=evaluate()*len(ids['validation'])/len(validation.encode())/0.69314718056,steps=2000),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
