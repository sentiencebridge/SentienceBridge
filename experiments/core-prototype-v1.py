"""Local synthetic core prototype. Real frozen weights; no production credentials or data."""
import argparse,torch,sys,pathlib,json,hashlib,itertools
from torch import nn
from torch.nn import functional as F
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'genesis-source/genesis'))
sys.path.insert(0,str(ROOT/'eden-source/experiments/games/eden'))
from generative_v147 import LM,words
from interference_v39c import HardTrain
torch.set_num_threads(2)
class RelationAttention(nn.Module):
 def __init__(self):
  super().__init__()
  coords=torch.tensor(list(itertools.product(range(3),repeat=2)))
  delta=(coords[None,:,:]-coords[:,None,:])%3
  d=delta[:,:,0]*3+delta[:,:,1]
  self.register_buffer('delta',d)
  self.query=nn.Embedding(9,24);self.key=nn.Embedding(9,24)
  self.value=nn.Linear(9,9,bias=False)
 def forward(self,x):
  x=x.reshape(-1,9,10);b=x.size(0);valid=1-x[:,:,9];v=x[:,:,:9].argmax(-1)
  q=self.query(self.delta).reshape(81,24)
  k=self.key(self.delta).reshape(81,24)
  scores=(q@k.T)/24**.5
  mask=(valid[:,:,None]*valid[:,None,:]*(1-torch.eye(9,device=x.device))).reshape(b,81)
  weights=(scores[None]+(1-mask[:,None,:])*-1e4).softmax(-1)
  values=self.value(F.one_hot(self.delta[v[:,:,None],v[:,None,:]],9).float()).reshape(b,81,9)
  relative=(weights@values).reshape(b,9,9,9)
  offsets=self.delta[v,:][:,:,None,:].expand(-1,-1,9,-1)
  absolute=relative.gather(-1,offsets)
  return ((absolute*valid[:,:,None,None]).sum(1)/valid.sum(1).clamp_min(1)[:,None,None]).reshape(b,81)


def file(name):return next((ROOT/'checkpoints').rglob(name))
class Core:
 def __init__(self):
  self.paths=[file(n) for n in ('v39c-3701.pt','eden-v114-11403-replay.pt','omega-v8-61002.pt','g19-14701.pt')]
  self.pins=[hashlib.sha256(p.read_bytes()).hexdigest() for p in self.paths]
  self.eden=HardTrain();self.eden.load_state_dict(torch.load(self.paths[0],weights_only=True));self.eden.eval()
  self.reader=nn.Sequential(nn.Linear(34,16),nn.Tanh(),nn.Linear(16,3));self.reader.load_state_dict(torch.load(self.paths[1],weights_only=True));self.reader.eval()
  self.omega=RelationAttention();self.omega.load_state_dict(torch.load(self.paths[2],weights_only=True));self.omega.eval()
  g=torch.load(self.paths[3],weights_only=True);self.lm=LM(len(g['vocab']),g['dim'],g['context']);self.lm.load_state_dict(g['state']);self.lm.eval();self.v=g['vocab'];self.ix={w:i for i,w in enumerate(self.v)}
 @torch.no_grad()
 def language(self,q):
  if not isinstance(q,str) or not q.strip() or len(q)>400:raise ValueError('prompt length')
  tokens=words(q);ids=[2]+[self.ix.get(w,1) for w in tokens]+[3]
  if 1 in ids or len(ids)>40:return {'answer':None,'reason':'unsupported vocabulary or context','experimental':True}
  result=[]
  for _ in range(24):
   z=self.lm(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax())
   if k==4:break
   ids.append(k);result.append(self.v[k])
  return {'answer':' '.join(result),'experimental':True}
 @torch.no_grad()
 def memory(self,initial,updates):
  if type(initial)!=int or not 0<=initial<=2 or not isinstance(updates,list) or len(updates)>128 or any(type(v)!=int or not 0<=v<=2 for v in updates):raise ValueError('memory values 0–2, at most 128 writes')
  h=torch.zeros(1,2,16)
  for i,v in enumerate([initial]+updates):
   a=torch.tensor([[int(v==0),int(v==1),int(v==2),int(i==0),int(i!=0)]],dtype=torch.float32)
   candidate=self.eden.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
   h=torch.where((self.eden.gate(a)>0)[:,:,None],candidate,h)
  out=self.reader(torch.cat((h.flatten(1).expand(2,-1),torch.eye(2)),1)).argmax(1).tolist()
  return {'initial_prediction':out[0],'current_prediction':out[1],'experimental':True}
 @torch.no_grad()
 def reason(self,observations,target):
  if not isinstance(observations,list) or len(observations)!=5 or type(target)!=int or not 0<=target<=8:raise ValueError('five observed pairs, target 0–8 required')
  x=torch.zeros(9,10);x[:,9]=1;seen=set();recovered=[]
  for pair in observations:
   if not isinstance(pair,list) or len(pair)!=2 or any(type(v)!=int or not 0<=v<=8 for v in pair):raise ValueError('pair values 0–8')
   j,v=pair
   if j in seen or j==target:raise ValueError('distinct observed indices; unobserved target')
   seen.add(j);a,b=divmod(v,3)
   a=self.memory((a+1)%3,[a])['current_prediction'];b=self.memory((b+1)%3,[b])['current_prediction'];r=3*a+b
   recovered.append([j,r]);x[j,9]=0;x[j,r]=1
  scores=self.omega(x.flatten()[None]).reshape(9,9)[target];p=int(scores.argmax());places=['grove','river','tower'];a,b=divmod(p,3)
  ctx=f'alder was at the {places[(a+1)%3]}. birch is at the {places[b]}. update: alder is at the {places[a]}.'
  answers=[self.language(ctx+' where is '+n+' now?')['answer'] for n in ('alder','birch')]
  return {'prediction':p,'recovered_observations':recovered,'neural_language':answers,'experimental':True,'domain':'synthetic 3x3 affine mapping; not general reasoning','confidence_calibrated':False}
def dispatch(c,r):
 if not isinstance(r,dict):raise ValueError('request')
 op=r.get('operation')
 if op=='genesis':return c.language(r.get('prompt'))
 if op=='eden':return c.memory(r.get('initial'),r.get('updates'))
 if op=='omega':return c.reason(r.get('observations'),r.get('target'))
 raise ValueError('unsupported operation')
def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--json',help='one request in JSON');a=p.parse_args();c=Core()
 if a.smoke:
  assert c.memory(0,[1,2])['current_prediction']==2
  assert c.language('unrecognizedword')['answer'] is None
  r=c.reason([[0,0],[1,1],[2,2],[3,3],[4,4]],5);assert r['prediction']==5 and r['recovered_observations']==[[0,0],[1,1],[2,2],[3,3],[4,4]],r
  assert c.pins==[hashlib.sha256(p.read_bytes()).hexdigest() for p in c.paths];print('Core prototype: memory, vocabulary rejection, neural prediction, immutable checkpoints passed');print(json.dumps(r));return
 if a.json:
  print(json.dumps(dispatch(c,json.loads(a.json))));return
 print('Local synthetic core. JSON requests, or quit. No data saved.')
 print('Examples: '+json.dumps({'operation':'eden','initial':0,'updates':[1,2]}))
 print(json.dumps({'operation':'genesis','prompt':'hello'}))
 print(json.dumps({'operation':'omega','observations':[[0,0],[1,1],[2,2],[3,3],[4,4]],'target':5}))
 while True:
  try:
   raw=input('> ')
   if raw=='quit':break
   if len(raw)>4096:raise ValueError('request too long')
   print(json.dumps(dispatch(c,json.loads(raw))))
  except (EOFError,KeyboardInterrupt):break
  except (ValueError,TypeError) as e:print(json.dumps({'error':str(e)}))
if __name__=='__main__':main()
