"""V36: fixed-size event window ablation; compare full history and compressed inputs."""
import collections,json,random,sys,hashlib
from pathlib import Path
import torch
from observation_freeze_v29 import Frozen
from observation_bound_v27 import digest
from replay_v3 import replay
from train_entity_memory_v71 import Model

def main(root):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 groups=collections.defaultdict(list);denied=collections.Counter()
 for seed in range(46000,46024,6):
  rng=random.Random(seed)
  worlds={str(k):replay(k)[1:] for k in range(seed,seed+6)}
  gate=Frozen({k:tuple(map(digest,v)) for k,v in worlds.items()})
  hist={(k,a):[[0,i,2,2]] for k in worlds for i,a in enumerate(('A','B'))}
  cursor={k:0 for k in worlds};delayed=[];clock=0
  while any(cursor[k]<len(v) for k,v in worlds.items()):
   clock+=1
   k=rng.choice([k for k,v in worlds.items() if cursor[k]<len(v)])
   j=cursor[k];f=worlds[k][j];o=f['observation'];a=o['agent'];i=('A','B').index(a);expected=i if o['cargo'] else 2
   assert not gate.admit(k,f,j+1,('B' if a=='A' else 'A'));denied['wrong_actor']+=1
   if j+1<len(worlds[k]):
    nxt=worlds[k][j+1];assert not gate.admit(k,nxt,j+2,nxt['observation']['agent']);denied['future']+=1
   for other,v in worlds.items():
    if other!=k and j<len(v) and digest(v[j])!=digest(f):
     assert not gate.admit(k,v[j],j+1,a);denied['foreign']+=1;break
   bad=dict(f,unexpected=True);assert not gate.admit(k,bad,j+1,a);denied['mutated']+=1
   assert gate.admit(k,f,j+1,a);cursor[k]+=1
   assert not gate.admit(k,f,j+1,a);denied['duplicate']+=1
   h=hist[k,a];delayed.append((clock+12,tuple(tuple(r) for r in h),i,expected))
   ready=[r for r in delayed if r[0]<=clock];delayed=[r for r in delayed if r[0]>clock]
   for _,past,actor,target in ready:groups[len(past)].append((past,actor,target))
   if f['outcome']['event']=='collect':h.append([1,i,2,i])
   elif f['outcome']['event']=='deliver':h.append([1,i,i,2])
  for _,past,actor,target in delayed:groups[len(past)].append((past,actor,target))
 for seed in (7101,7102):
  p=next(Path(root).rglob(f'object_slots-{seed}.pt'));before=hashlib.sha256(p.read_bytes()).hexdigest()
  m=Model(True);m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));m.eval();total=correct=short=0;max_history=0
  with torch.no_grad():
   for rows in groups.values():
    for start in range(0,len(rows),128):
     x,q,y=map(torch.tensor,zip(*rows[start:start+128]));correct+=int(m(x,q).argmax(-1).eq(y).sum());total+=len(y)
     max_history=max(max_history,x.shape[1]);small=x if x.shape[1]<=3 else torch.cat((x[:,:1],x[:,-2:]),dim=1);short+=int(m(small,q).argmax(-1).eq(y).sum())
  assert hashlib.sha256(p.read_bytes()).hexdigest()==before
  print(json.dumps(dict(protocol='eden-v36-window-ablation',seed=seed,total=total,correct=correct,window_correct=short,max_history=max_history,window_max=3,denied=dict(denied),checkpoint_unchanged=True,delay_target=12,authority=False)),flush=True);assert correct==total
if __name__=='__main__':main(sys.argv[1])
