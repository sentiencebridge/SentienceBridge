"""V134b: frozen paraphrase generalization diagnostic, same dialogue seeds and concepts."""
import sys,json,pathlib,torch
import composition_v134 as v
from write_isolation_v133 import Memory133
from frozen_lexical_v116 import digest
FRESH=[['assign {e} {a} the value {v}','update the {a} of {e} to {v}'],['switch attention to {e}','let us talk about {e}'],['what is the {a} of {e}','provide {e} {a}'],['what is the current value of its {a}','provide its {a}']]
def main(root):
 torch.set_num_threads(2);original=v.TEST
 for seed in (11501,11502,11503):
  p=next(pathlib.Path(root).rglob(f'v134-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  m=v.Parse();m.load_state_dict(ck['composition_parser']);m.eval();d=v.Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=v.Attention();att.load_state_dict(ck['attention133']);att.eval()
  v.TEST=original;a=v.evaluate(m,d,mem,att,seed+7340000,128);v.TEST=FRESH;b=v.evaluate(m,d,mem,att,seed+7340000,128);assert digest(p)==h
  print(json.dumps(dict(protocol='genesis-v134b-paraphrase',seed=seed,baseline=a,fresh=b,authority=False,caveat='Frozen parser, decoder and memory; new synthetic wording, same concepts and matched event streams. No open-domain claim.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
