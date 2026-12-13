"""V126b: isolate lexical normalization vs learned encoder on fresh dialogues.
Explicit synonym mapping is an engineered baseline, not learned semantic knowledge."""
import sys,json,pathlib,torch,re
import semantic_v126 as v
from frozen_lexical_v116 import digest
from raw_memory_v122b import Encoder,vec
from entity_attention_v125 import Attention,Memory,Response
MAP={w:words[0] for words in v.SYN for w in words}
original=v.parse
def normalized(m,q):
 ts=re.findall('[a-z0-9]+',q.lower())
 if sum(w in MAP for w in ts)>1:return None
 return original(m,' '.join(MAP.get(w,w) for w in ts))
def main(root):
 torch.set_num_threads(2)
 for seed in (11501,11502,11503):
  src=next(pathlib.Path(root).rglob(f'v126-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True)
  enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();att=Attention();att.load_state_dict(ck['attention']);att.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval();dec=Response();dec.load_state_dict(ck['response']);dec.eval()
  v.parse=original;raw=v.evaluate(enc,att,mem,dec,seed+226000)
  v.parse=normalized;mapped=v.evaluate(enc,att,mem,dec,seed+226000)
  assert digest(src)==h
  print(json.dumps(dict(protocol='genesis-v126b-lexical-ablation',seed=seed,raw=raw,mapped=mapped,authority=False,caveat='Explicit synonym dictionary; fresh synthetic dialogues, same templates, no new training.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
