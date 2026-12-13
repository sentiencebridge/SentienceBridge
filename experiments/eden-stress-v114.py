"""Causal integration: use actual frozen Eden recurrent cell, G13 generator, and matched controls.
Structured memory inputs and a hand-authored three-location adapter, no live data."""
import sys,pathlib,torch,random,json,hashlib
from torch.nn import functional as F
root,genroot,edenroot,out,length,seed,model_seed,generation=sys.argv[1:];assert generation in ('g13','g18');model_seed=int(model_seed);assert model_seed in (14701,14702);length=int(length);seed=int(seed);assert length in (2048,4096) and seed in (11401,11402)
sys.path.insert(0,str(pathlib.Path(root)/'genesis-source/genesis'))
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from generative_v147 import LM,words
from interference_v39c import HardTrain
torch.set_num_threads(2)
gp=next(pathlib.Path(genroot).rglob(f'{generation}-{model_seed}.pt'));ep=next(pathlib.Path(edenroot).rglob('v39c-3701.pt'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();pins=(sha(gp),sha(ep))
g=torch.load(gp,weights_only=True);lm=LM(len(g['vocab']),g['dim'],g['context']);lm.load_state_dict(g['state']);lm.eval();base=HardTrain();base.load_state_dict(torch.load(ep,weights_only=True));base.eval()
places=['grove','river','tower'];names=['alder','birch','cedar','willow'];ix={s:i for i,s in enumerate(g['vocab'])}
@torch.no_grad()
def answer(q):
 ids=[2]+[ix.get(w,1) for w in words(q)]+[3];output=[]
 for _ in range(24):
  logits=lm(torch.tensor([ids[-64:]]))[0,-1].clone();logits[:4]=-float('inf');k=int(logits.argmax())
  if k==4:break
  output.append(g['vocab'][k]);ids.append(k)
 return ' '.join(output)
rng=random.Random(seed);n=48;history=[];gold=[]
for i in range(n):
 start=[rng.randrange(3) for _ in names];current=start[:];events=[(e,v,0) for e,v in enumerate(start)]
 for j in range(length):
  e=rng.randrange(4);v=rng.randrange(3);op=1 if rng.random()<.35 else 2;events.append((e,v,op))
  if op==1:current[e]=v
 target=rng.randrange(4);history.append(events);gold.append((target,start[target],current[target],current[(target+1)%4]))
h=torch.zeros(n,4,2,16);idx=torch.arange(n);rows=torch.tensor(history)
with torch.no_grad():
 for t in range(rows.shape[1]):
  e,v,op=rows[:,t].unbind(1);a=torch.cat((F.one_hot(v,3).float(),(op==0).float()[:,None],(op==1).float()[:,None]),1);old=h[idx,e];candidate=base.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),old.reshape(-1,16)).reshape(-1,2,16);h[idx,e]=torch.where((base.gate(a)>0)[:,:,None],candidate,old)
 read=base.read(h[idx,torch.tensor([a[0] for a in gold])]).argmax(-1)
 other_read=base.read(h[idx,torch.tensor([(a[0]+1)%4 for a in gold])]).argmax(-1)
 # Counterfactual replay: a fresh explicit write updates one slot, other slots stay unchanged.
 targets=torch.tensor([a[0] for a in gold]); before=h.clone(); newval=(torch.tensor([a[2] for a in gold])+1)%3
 a=torch.cat((F.one_hot(newval,3).float(),torch.zeros(n,1),torch.ones(n,1)),1);old=h[idx,targets];candidate=base.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),old.reshape(-1,16)).reshape(-1,2,16);h[idx,targets]=torch.where((base.gate(a)>0)[:,:,None],candidate,old)
 replay=base.read(h[idx,targets]).argmax(-1)[:,1]; unchanged=all(torch.equal(h[i,j],before[i,j]) for i in range(n) for j in range(4) if j!=targets[i]);assert unchanged
reports=[]
for i,(target,start,current,other_truth) in enumerate(gold):
 name=names[target];actual=int(read[i,1]);stale=int(read[i,0]);question=f'where is {name} now?';expected=' '.join(words(f'{name} is now at the {places[current]}.'))
 def prompt(v):return f'{name} was at the {places[stale]}. update: {name} is at the {places[v]}. {question}'
 other=names[(target+1)%4];other_place=places[int(other_read[i,1])];multi=f'{name} was at the {places[stale]}. {other} is at the {other_place}. update: {name} is at the {places[actual]}.'
 reordered=f'{other} is at the {other_place}. {name} was at the {places[stale]}. update: {name} is at the {places[actual]}.'
 inverted=f'at the {other_place} is {other}. before that {name} was at the {places[stale]}. now {name} is at the {places[actual]}.'
 arms={'inverted_target':answer(f'{inverted} where is {name}?'),'inverted_other':answer(f'{inverted} where is {other}?'),'reordered_target':answer(f'{reordered} {question}'),'reordered_other':answer(f'{reordered} where is {other} now?'),'multi_target':answer(f'{multi} {question}'),'multi_other':answer(f'{multi} where is {other} now?'),'no_memory':answer(question),'neural_memory':answer(prompt(actual)),'stale_memory':answer(prompt(stale)),'corrupted_memory':answer(prompt((current+1)%3)),'oracle':answer(prompt(current))}
 reports.append(dict(id=i,truth=current,memory=actual,stale=stale,changed=start!=current,initial_truth=start,initial_memory_correct=stale==start,expected=expected,other_expected=' '.join(words(f'{other} is now at the {places[other_truth]}.')),other_memory_correct=int(other_read[i,1])==other_truth,answers=arms))
scores={k:sum(r['answers'][k]==r['other_expected' if k in ('multi_other','reordered_other','inverted_other') else 'expected'] for r in reports) for k in reports[0]['answers']};assert pins==(sha(gp),sha(ep))
pathlib.Path(out).write_text(json.dumps(reports));print(json.dumps(dict(protocol='eden-v114-checkpoint-comparison',generation=generation,checkpoint_hashes=pins,length=length,seed=seed,model_seed=model_seed,n=n,counterfactual_write_correct=int((replay==newval).sum()),untouched_slots_preserved=unchanged,memory_correct=sum(r['memory']==r['truth'] for r in reports),scores=scores,initial_memory_correct=sum(r['initial_memory_correct'] for r in reports),other_memory_correct=sum(r['other_memory_correct'] for r in reports),changed=sum(r['changed'] for r in reports),changed_scores={k:sum(r['changed'] and r['answers'][k]==r['other_expected' if k in ('multi_other','reordered_other','inverted_other') else 'expected'] for r in reports) for k in scores},authority=False,caveat='Known structured writes and selected entity indices; explicit adapter; both answers scored against simulated world state; G13 and G18 evaluated on identical fresh histories; no model updates; inversion probe is diagnostic. No autonomous action.')))
