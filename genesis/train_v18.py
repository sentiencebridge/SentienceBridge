"""V18 continued language acquisition: preserve V17, evaluate identical fixed validation windows."""
import json, random, sys, math
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Genesis, Config

def main(root,stories,out):
    root,stories,out=map(Path,(root,stories,out))
    out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('checkpoint.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    m=Genesis(cfg);m.load_state_dict(ck['model'])
    tok.save(str(out/'tokenizer.json'))
    texts={k:(stories/(k+'.txt')).read_text() for k in ('train','validation')}
    ids={k:torch.tensor(tok.encode(v).ids) for k,v in texts.items()}
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4)
    def batch(split,rng):
        v=ids[split];starts=[rng.randrange(len(v)-128) for _ in range(8)]
        return torch.stack([v[i:i+128] for i in starts]),torch.stack([v[i+1:i+129] for i in starts])
    @torch.no_grad()
    def evaluate():
        m.eval();rng=random.Random(190)
        losses=[]
        for _ in range(30):
            _,loss=m(*batch('validation',rng));losses.append(loss.item())
        return sum(losses)/len(losses)
    prompts=['Once upon a time','One day, a little girl','The sun was shining','A small dog found a ball.','The boy was sad because','Mia put her book on the table.']
    def samples(step):
        m.eval();torch.manual_seed(1701)
        rows=[]
        for p in prompts:
            for temperature in [.8, .4]:
                x=torch.tensor([tok.encode(p).ids])
                y=m.generate(x,steps=80,temperature=temperature)[0].tolist()
                rows.append(dict(prompt=p,temperature=temperature,actual=tok.decode(y)))
        (out/f'samples_{step}.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps(dict(step=step,samples=rows)),flush=True)
    baseline=evaluate();history=[dict(step=0,validation_loss=baseline)]
    print(json.dumps(history[0]),flush=True);samples(0)
    rng=random.Random(1801);torch.manual_seed(1802)
    for step in range(1,4001):
        m.train();_,loss=m(*batch('train',rng))
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%500==0:
            record=dict(step=step,loss=loss.item(),validation_loss=evaluate())
            history.append(record);print(json.dumps(record),flush=True)
            (out/'metrics.json').write_text(json.dumps(history,indent=2))
            torch.save(dict(model=m.state_dict(),config=vars(cfg),steps=ck.get('steps',2000)+step),out/'checkpoint.pt')
    samples(4000)
if __name__=='__main__':main(*sys.argv[1:])
