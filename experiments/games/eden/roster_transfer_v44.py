"""V44 roster-relative identity extraction and ambiguity rejection, frozen neural memory.
New names are supplied in a roster; text binding is deterministic and event/value prediction learned."""
import sys,json,pathlib,torch,re,hashlib
from text_extraction_v43 import Extract,vec
from text_routing_v42 import cases,HELD,NAMES,VALUES
from interference_v39c import HardTrain
from torch.nn import functional as F
ROSTER=['linden','maple','spruce','elm']
@torch.no_grad()
def parse(m,q):
 ts=re.findall('[a-z]+',q.lower());ids=[ROSTER.index(w) for w in ts if w in ROSTER]
 if len(ids)!=1 or sum(w in VALUES for w in ts)!=1 or any(w in ts for w in ['not','never']):return None
 text=' '.join(NAMES[ids[0]] if w in ROSTER else w for w in ts);o,e,v=m(vec(text)[None]);return [int(e.argmax()),int(v.argmax()),int(o.argmax())]
@torch.no_grad()
def score(base,m,x,y):
 lookup=torch.tensor([parse(m,HELD[o].format(e=ROSTER[e],v=VALUES[v])) for e in range(4) for v in range(3) for o in range(3)]);pred=lookup[(x[:,:,0]*3+x[:,:,1])*3+x[:,:,2]]
 h=torch.zeros(len(x),4,2,16);idx=torch.arange(len(x))
 for t in range(x.shape[1]):
  e,v,op=pred[:,t].T;z=torch.cat((F.one_hot(v,3).float(),(op==0).float()[:,None],(op==1).float()[:,None]),1)
  old=h[idx,e];candidate=base.cell(z[:,None,:].expand(-1,2,-1).reshape(-1,5),old.reshape(-1,16)).reshape(-1,2,16);g=base.gate(z)>0;h[idx,e]=torch.where(g[:,:,None],candidate,old)
 out=base.read(h).argmax(-1);return dict(events=x.shape[0]*x.shape[1],exact=int((pred==x).all(-1).sum()),pairs=int((out==y).all(-1).sum()),total_pairs=len(x)*4)
def main(root,extract):
 torch.set_num_threads(2)
 for seed in (3701,3702):
  p=next(pathlib.Path(root).rglob(f'v39c-{seed}.pt'));q=next(pathlib.Path(extract).rglob(f'v43-{seed}.pt'));hashes=[hashlib.sha256(z.read_bytes()).hexdigest() for z in (p,q)];base=HardTrain();base.load_state_dict(torch.load(p,weights_only=True));base.eval();m=Extract();m.load_state_dict(torch.load(q,weights_only=True)['extractor']);m.eval()
  bad=['elm and maple changed to north','elm changed to north and south','never elm changed to north','unknown changed to north'];assert all(parse(m,s) is None for s in bad)
  scores={l:score(base,m,*cases(seed+440000+l,80,l)) for l in (128,1024)};assert hashes==[hashlib.sha256(z.read_bytes()).hexdigest() for z in (p,q)]
  print(json.dumps(dict(protocol='eden-v44-roster-transfer',seed=seed,scores=scores,rejected=len(bad),authority=False,caveat='Supplied new roster mapped positionally to known slots; no learned open-world name discovery. Frozen extractor and memory.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
