"""Frozen neural observation memory -> symbolic hypothesis revision -> frozen neural language.
Synthetic evidence only; no commercial or owner data, no weight updates."""
import sys,pathlib,hashlib,json,itertools,torch
from torch.nn import functional as F
root,casefile,genroot,edenroot,out=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'genesis-source/genesis'))
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from generative_v147 import LM,words
from interference_v39c import HardTrain
torch.set_num_threads(2)
gp=next(pathlib.Path(genroot).rglob('g13-14701.pt')); ep=next(pathlib.Path(edenroot).rglob('v39c-3701.pt'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=[sha(gp),sha(ep)]
g=torch.load(gp,weights_only=True); lm=LM(len(g['vocab']),g['dim'],g['context']);lm.load_state_dict(g['state']);lm.eval()
mem=HardTrain();mem.load_state_dict(torch.load(ep,weights_only=True));mem.eval()
ix={s:i for i,s in enumerate(g['vocab'])}; places=['grove','river','tower']
cases=json.loads(pathlib.Path(casefile).read_text()); assert len(cases)==36
perms=list(itertools.permutations(range(3))); hypotheses=list(itertools.product(perms,perms)); transfer=[2,5,6,7,8]
def pred(h,d):return 3*h[0][d//3]+h[1][d%3]
def infer(rows):
 c=[h for h in hypotheses if all((pred(h,r['door'])==r['tool'])==r['opened'] for r in rows)]
 return [next(iter(v)) if len(v:=set(pred(h,d) for h in c))==1 else None for d in transfer],len(c)
@torch.no_grad()
def neural(rows):
 # Separate addressed slots, one trained current-state cell per observed answer.
 v=torch.tensor([int(r['opened']) for r in rows]); h=torch.zeros(len(rows),2,16)
 for op in (0,1):
  a=torch.cat((F.one_hot(v if op==1 else torch.full_like(v,2),3).float(),torch.full((len(rows),1),float(op==0)),torch.full((len(rows),1),float(op==1))),1)
  candidate=mem.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
  h=torch.where((mem.gate(a)>0)[:,:,None],candidate,h)
 read=mem.read(h).argmax(-1)[:,1].tolist()
 return [dict(r,opened=bool(v)) for r,v in zip(rows,read) if v in (0,1)],sum(v==int(r['opened']) for r,v in zip(rows,read))
@torch.no_grad()
def generate(q):
 ids=[2]+[ix.get(w,1) for w in words(q)]+[3]; output=[]
 for _ in range(24):
  logits=lm(torch.tensor([ids[-64:]]))[0,-1].clone();logits[:4]=-float('inf');k=int(logits.argmax())
  if k==4:break
  output.append(g['vocab'][k]);ids.append(k)
 return ' '.join(output)
def say(tool,truth):
 if tool is None:return False
 # Explicit typed adapter from rule output to trained vocabulary; both digits must be correctly expressed.
 a,b=divmod(tool,3);x,y=divmod(truth,3)
 context=f'alder was at the {places[(a+1)%3]}. birch is at the {places[b]}. update: alder is at the {places[a]}.'
 return generate(context+' where is alder now?')==' '.join(words(f'alder is now at the {places[x]}.')) and generate(context+' where is birch now?')==' '.join(words(f'birch is now at the {places[y]}.'))
totals=dict(observations=0,decoded=0,raw=0,hybrid=0,language=0,no_memory=0,corrupted=0,stale=0,revision=0,revision_language=0,revision_needed=0,revision_abstained=0,n=0,revision_n=0)
for case in cases:
 previous=None
 for phase in case['phases']:
  rows=phase['observations']; truth=phase['truth']; decoded,n=neural(rows)
  totals['observations']+=len(rows);totals['decoded']+=n
  raw,_=infer(rows); current,_=infer(decoded)
  if phase['phase']==0:
   bad=[dict(decoded[0],opened=not decoded[0]['opened'])]+decoded[1:] if decoded else []
   broken,_=infer(bad); empty,_=infer([])
   for i,t in enumerate(truth):
    totals['n']+=1;totals['raw']+=raw[i]==t;totals['hybrid']+=current[i]==t;totals['language']+=say(current[i],t);totals['corrupted']+=broken[i]==t;totals['no_memory']+=empty[i]==t
   previous=decoded
  else:
   old,_=infer(previous);combined,k=infer(previous+decoded)
   if k==0:totals['revision_needed']+=1; revised=current
   else:revised=combined
   for i,t in enumerate(truth):
    totals['revision_n']+=1;totals['stale']+=old[i]==t;totals['revision']+=revised[i]==t;totals['revision_language']+=say(revised[i],t);totals['revision_abstained']+=revised[i] is None
assert pins==[sha(gp),sha(ep)]
report=dict(protocol='omega-v5-frozen-neural-evidence-revision',totals=totals,checkpoint_hashes=pins,authority=False,caveat='Finite known symbolic factorization; neural memory is explicitly addressed, language uses a typed adapter; no neural weight learning, independent open-ended discovery, or general intelligence claim.')
print(json.dumps(report),flush=True);pathlib.Path(out).write_text(json.dumps(report,indent=2))
