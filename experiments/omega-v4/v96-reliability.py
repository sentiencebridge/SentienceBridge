"""V12: frozen V8 selective prediction under fresh matched and shifted families."""
import torch,sys,pathlib,hashlib,itertools,random,json,importlib
sys.path.insert(0,'prometheus-source/experiments/prometheus')
prometheus=importlib.import_module('runtime-v31')

sys.path.insert(0,'integration-source/research_tracking/integration');sys.path.insert(0,'phi-source/experiments/phi')
from phi_v26_native import line_vote
from phi_v1 import points as phi_points
EdenTransport=importlib.import_module('eden-native-adapter-v1').EdenTransport
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,out,prior_root=sys.argv[1:]
transport=EdenTransport('/tmp/eden','/tmp/v130','/tmp/v133')
class Model8(nn.Module):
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


matrices=[m for m in itertools.product(range(3),repeat=4) if (m[0]*m[3]-m[1]*m[2])%3];random.Random(61001).shuffle(matrices);train,held=matrices[:36],matrices[36:]
def episodes(seed,n,families):
 rng=random.Random(seed);rows=[]
 for _ in range(n):
  m=rng.choice(families);u,v=rng.randrange(3),rng.randrange(3);t=[3*((m[0]*x+m[1]*y+u)%3)+(m[2]*x+m[3]*y+v)%3 for x,y in itertools.product(range(3),repeat=2)];rows.append((t,rng.sample(range(9),5)))
 return rows
@torch.no_grad()
def logits(m,rows,noise):
 x=torch.zeros(len(rows),9,10);x[:,:,9]=1;y=torch.tensor([t for t,s in rows]);mask=torch.ones(len(rows),9,dtype=torch.bool)
 for i,(t,s) in enumerate(rows):
  for k,j in enumerate(s):x[i,j,9]=0;x[i,j,(t[j]+int(k<noise)*(1+(j+k)%8))%9]=1;mask[i,j]=False
 raw=m(x.flatten(1)).reshape(-1,9,9)
 votes=[raw];errs=[]
 for k in range(5):
  z=x.clone()
  for i,(_,s) in enumerate(rows):z[i,s[k]]=0;z[i,s[k],9]=1
  pred=m(z.flatten(1)).reshape(-1,9,9);votes.append(pred)
  ids=torch.tensor([ss[k] for _,ss in rows]);obs=x[torch.arange(len(rows)),ids,:9].argmax(-1);errs.append(-pred[torch.arange(len(rows)),ids].log_softmax(-1).gather(1,obs[:,None]).squeeze(1))
 stack=torch.stack(votes[1:],1);bad=torch.stack(errs,1).argmax(1);chosen=stack[torch.arange(len(rows)),bad];return raw[mask],torch.stack(votes).mean(0)[mask],chosen[mask],y[mask]
# Compare frozen neural reconstruction with nearest consistent affine hypothesis.
# Full hypothesis family is public task structure, not a learned representation.
hyp=torch.tensor([ [3*((a*x+b*y+u)%3)+(c*x+d*y+v)%3 for x,y in itertools.product(range(3),repeat=2)] for a,b,c,d in matrices for u,v in itertools.product(range(3),repeat=2)])
models=[];pins=[]
for seed in (61002,61003):
 p=next(pathlib.Path(root).rglob(f'omega-v8-{seed}.pt'));pins.append((p,hashlib.sha256(p.read_bytes()).hexdigest()));m=Model8();m.load_state_dict(torch.load(p,weights_only=True));m.eval();models.append(m)
# Target-specific expected information gain through a noisy symmetric channel.
def marginal(p,j):return torch.zeros(9).scatter_add_(0,hyp[:,j],p)
def entropy(q):return float(-(q*q.clamp_min(1e-12).log()).sum())
def update(p,j,v,reliability):
 q=p*torch.where(hyp[:,j]==v,reliability,(1-reliability)/8);return q/q.sum()
def utility(p,j,target,r):
 q=marginal(p,j)*r+(1-marginal(p,j))*(1-r)/8
 return entropy(marginal(p,target))-sum(float(q[v])*entropy(marginal(update(p,j,v,r),target)) for v in range(9))
# Train a shared candidate scorer to imitate target utility from posterior summaries.
# Joint target/candidate probabilities are calculated from known task hypotheses.
def feat(p,j,target,r):
 joint=torch.zeros(81).scatter_add_(0,hyp[:,j]*9+hyp[:,target],p)
 return torch.cat((joint,torch.tensor([r])))
def richer(p,j,target,r,remaining):
 joint=feat(p,j,target,r);a=marginal(p,j);b=marginal(p,target)
 return torch.cat((joint,torch.tensor([entropy(a),entropy(b),float(a.max()),float(b.max()),len(remaining)/3]),a,b))
def fixture(row,obs,count,rng,channels=(.65,.85,.97)):
 values=torch.tensor([row[j] for j in obs])
 for k in rng.sample(range(5),count):values[k]=(values[k]+rng.randrange(1,9))%9
 missing=[j for j in range(9) if j not in obs];target=missing[-1];pool=missing[:-1]
 rel={j:r for j,r in zip(rng.sample(pool,len(pool)),channels)}
 response={j:row[j] if rng.random()<rel[j] else (row[j]+rng.randrange(1,9))%9 for j in pool}
 prior=(-2.1*(hyp[:,obs]!=values).sum(1).float()).softmax(0)
 return prior,target,pool,rel,response,{j:int(v) for j,v in zip(obs,values)}
# Independent sampling RNG; preserve V74 fixture generation and exact control choices.
def sample_reliability(p0,target,selected,rs,response,seed):
 r=random.Random(seed);a,b=r.random(),r.random();n=32
 def sobol(i,second=False):
  g=i^(i>>1);v=1<<31;x=0
  while g:
   if g&1:x^=v
   v=(v^(v>>1)) if second else v>>1;g>>=1
  return x/2**32
 points={'phi_pinned':list(zip(phi_points('shifted_grid',n,random.Random(seed)),phi_points('golden',n,random.Random(seed+1)))),'phi':[((i/n+a)%1,(i/((1+5**.5)/2)+b)%1) for i in range(n)],'sobol':[((sobol(i)+a)%1,(sobol(i,True)+b)%1) for i in range(n)],'random':[(r.random(),r.random()) for _ in range(n)]}
 out={}
 for name,pts in points.items():
  u=torch.tensor(pts);p=p0.expand(n,-1).clone()
  for k,j in enumerate(selected):
   # Symmetric bounded uncertainty around estimated reliability; fixed width, no fit on held labels.
   width=min(.15,rs[j]-.15,.995-rs[j]);rr=rs[j]+(2*u[:,k]-1)*max(0,width)
   p=p*torch.where(hyp[:,j][None,:]==response[j],rr[:,None],(1-rr[:,None])/8);p=p/p.sum(1,keepdim=True)
  out[name]=marginal(p.mean(0),target)
 return out

# Learn reliability from independent, previously audited synthetic outcomes.
reports=[]
for seed in (61002,61003):
 torch.manual_seed(seed);source=next(pathlib.Path(prior_root).rglob(f'omega-v22-policy-{seed}.pt'));pin=hashlib.sha256(source.read_bytes()).hexdigest()
 policy=nn.Sequential(nn.Linear(82,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1));policy.load_state_dict(torch.load(source,weights_only=True));policy.eval()
 rng=random.Random(seed+30000)
 def audit_features(r,n,rng):
  bits=[int(rng.random()<r) for _ in range(n)];return [sum(bits)/n,n/32,sum(bits[-4:])/4]
 X=[];Y=[]
 for _ in range(2048):
  r=rng.uniform(.25,.99);X.append(audit_features(r,rng.choice((4,8,16,32)),rng));Y.append(r)
 X=torch.tensor(X);Y=torch.tensor(Y);model=nn.Sequential(nn.Linear(3,24),nn.Tanh(),nn.Linear(24,1),nn.Sigmoid());opt=torch.optim.Adam(model.parameters(),lr=.005)
 for step in range(600):
  idx=torch.randint(len(X),(64,));loss=(model(X[idx]).flatten()-Y[idx]).square().mean();opt.zero_grad();loss.backward();opt.step()
 # Independent shift-aware training data. Compare against the stationary learner.
 X2=[];Y2=[];rr=random.Random(seed+34000)
 for _ in range(2048):
  current=rr.uniform(.2,.99);old=rr.uniform(.2,.99);n_a=rr.choice((4,8,16,32))
  bits=[int(rr.random()<(old if k<n_a//2 else current)) for k in range(n_a)]
  X2.append([sum(bits)/n_a,n_a/32,sum(bits[-4:])/4]);Y2.append(current)
 X2=torch.tensor(X2);Y2=torch.tensor(Y2);drift_model=nn.Sequential(nn.Linear(3,24),nn.Tanh(),nn.Linear(24,1),nn.Sigmoid());opt2=torch.optim.Adam(drift_model.parameters(),lr=.005)
 for step in range(600):
  idx=torch.randint(len(X2),(64,));loss=(drift_model(X2[idx]).flatten()-Y2[idx]).square().mean();opt2.zero_grad();loss.backward();opt2.step()
 # Choose recency blend on independent synthetic audits, not test outcomes.
 val=random.Random(seed+35009);cases=[]
 for _ in range(1024):
  cur=val.uniform(.2,.99);old=val.uniform(.2,.99);n_a=val.choice((4,8,16,32))
  bits=[int(val.random()<(old if k<n_a//2 else cur)) for k in range(n_a)]
  cases.append(((sum(bits)+2)/(n_a+4),(sum(bits[-4:])+2)/8,cur,n_a))
 alpha=min((0,.25,.5,.75,1.),key=lambda a:sum(((1-a)*e+a*r-c)**2 for e,r,c,n_a in cases))
 # Fit separate recency weights by audit count on the same independent calibration data.
 by_length={n:min((0,.25,.5,.75,1.),key=lambda a:sum(((1-a)*e+a*r-c)**2 for e,r,c,k in cases if k==n)) for n in (4,8,16,32)}
 # Regularize extreme length-specific weights toward the pooled estimate.
 # Fixed half shrinkage chosen before evaluating fresh fixtures.
 shrink={n:(a+alpha)/2 for n,a in by_length.items()}
 # Fit reliability as a function of audit length and observed recent/full disagreement.
 # All bins fit on independent calibration rows; small bins shrink to pooled weight.
 def disagreement(e,r):return int(abs(e-r)>=.15)
 strat={}
 for n in (4,8,16,32):
  for d in (0,1):
   subset=[(e,r,c) for e,r,c,k in cases if k==n and disagreement(e,r)==d]
   a=min((0,.25,.5,.75,1.),key=lambda a:sum(((1-a)*e+a*r-c)**2 for e,r,c in subset)) if subset else alpha
   strat[n,d]=(len(subset)*a+32*alpha)/(len(subset)+32)
 # Estimate independent calibration residuals for the learned and recency estimators.
 with torch.no_grad():val_pred=[float(drift_model(torch.tensor([e,1.*n/32,r]))) for e,r,c,n in cases]
 # Calibrate a blend using exact audit summaries (undo smoothing for model input).
 with torch.no_grad():val_pred=[float(drift_model(torch.tensor([(e*(n+4)-2)/n,n/32,(r*8-2)/4]))) for e,r,c,n in cases]
 mix=min((0,.25,.5,.75,1.),key=lambda b:sum(((1-b)*((1-alpha)*e+alpha*r)+b*p-c)**2 for (e,r,c,n),p in zip(cases,val_pred)))
 # Fit a separate neural mixture for each audit length using calibration only.
 length_mix={n:min((0,.25,.5,.75,1.),key=lambda b:sum(((1-b)*((1-by_length[n])*e+by_length[n]*r)+b*p-c)**2 for (e,r,c,k),p in zip(cases,val_pred) if k==n)) for n in (4,8,16,32)}
 # Closed-form constrained least squares instead of quarter-grid weights.
 continuous={}
 for n in (4,8,16,32):
  rows=[(e,r,c) for e,r,c,k in cases if k==n]
  den=sum((r-e)**2 for e,r,c in rows)
  continuous[n]=max(0,min(1,sum((r-e)*(c-e) for e,r,c in rows)/max(den,1e-9)))
 # Fit affine calibration of estimated source reliability on separate audits.
 affine={}
 for n in (4,8,16,32):
  rows=[((1-by_length[n])*e+by_length[n]*r,c) for e,r,c,k in cases if k==n]
  mx=sum(x for x,c in rows)/len(rows);my=sum(c for x,c in rows)/len(rows)
  slope=sum((x-mx)*(c-my) for x,c in rows)/(sum((x-mx)**2 for x,c in rows)+.5)
  affine[n]=(my-slope*mx,slope)
 # Minimax calibration on independent stationary, improving and declining audit groups.
 robust_rng=random.Random(seed+44017);groups={g:[] for g in ('stable','up','down')}
 for group in groups:
  for _ in range(384):
   cur=robust_rng.uniform(.2,.99)
   old=cur if group=='stable' else robust_rng.uniform(.2,cur) if group=='up' else robust_rng.uniform(cur,.99)
   n=robust_rng.choice((4,8,16,32))
   bits=[int(robust_rng.random()<(old if k<n//2 else cur)) for k in range(n)]
   groups[group].append(((sum(bits)+2)/(n+4),(sum(bits[-4:])+2)/8,cur))
 robust_alpha=min((i/20 for i in range(21)),key=lambda a:max(sum(((1-a)*e+a*r-c)**2 for e,r,c in rows)/len(rows) for rows in groups.values()))
 # Tune prior mass on separate reliability audits only, with pooled prior centre.
 # No final task answers or test source reliabilities enter this fit.
 sparse_fit={}
 for n0 in (4,8,16,32):
  sub=[(e,r,c) for e,r,c,n in cases if n==n0]
  def loss(pair):
   mass,center=pair;return sum((((1-alpha)*e+alpha*r)*n0/(n0+mass)+center*mass/(n0+mass)-c)**2 for e,r,c in sub)/len(sub)
  sparse_fit[n0]=min(((m,c) for m in (0,1,2,4,8) for c in (.45,.5,.55,.6)),key=loss)
 for label,channels in [('matched',(.65,.85,.97)),('noisy',(.35,.55,.75)),('unseen',(.22,.62,.86)),('severe',(.16,.44,.72))]:
  for count in (1,2):
   rng=random.Random(seed+106001+count);res={k:[] for k in ('fixed','empirical','learned','hybrid25','hybrid50','recency','drift_learned','calibrated_recency','length_recency','shrunken_recency','stratified_recency','calibrated_mix','length_mix','continuous_recency','affine_recency','robust_recency','recency_affine_mean','recency_affine_quarter','disagreement_guarded','length_shrink_affine','sparse_prior','weak_sparse_prior','adaptive_sparse_prior','mixed_sparse_prior','disagreement_shrink','calibrated_sparse','robust_blend','sparse_guarded','length_guarded','sparse_consensus','disagreement_sparse','tempered','length_consensus','guarded_consensus','oracle')};mae={k:[] for k in ('fixed','empirical','learned','hybrid25','hybrid50','recency','drift_learned','calibrated_recency','length_recency','shrunken_recency','stratified_recency','calibrated_mix','length_mix','continuous_recency','affine_recency','robust_recency','recency_affine_mean','recency_affine_quarter','disagreement_guarded','length_shrink_affine','sparse_prior','weak_sparse_prior','adaptive_sparse_prior','mixed_sparse_prior','disagreement_shrink','calibrated_sparse','robust_blend','sparse_guarded','length_guarded','sparse_consensus','disagreement_sparse')}
   for episode_id,(row,obs) in enumerate(episodes(seed+106002,256,held)):
    p0,target,pool0,rel,response,observed=fixture(row,obs,count,rng,channels);features={}
    for j in pool0:
     n_a=rng.choice((4,8,16,32));old=rng.choice((.1,.3,.5,.7,.9))
     bits=[int(rng.random()<(old if (episode_id%3==0 and k<n_a//2) or (episode_id%3==1 and n_a//3<=k<2*n_a//3) else rel[j])) for k in range(n_a)]
     features[j]=[sum(bits)/n_a,n_a/32,sum(bits[-4:])/4]
    with torch.no_grad():learned={j:float(model(torch.tensor(features[j])).clamp(.15,.995)) for j in pool0}
    estimates={'fixed':{j:.75 for j in pool0},'empirical':{j:(features[j][0]*features[j][1]*32+2)/(features[j][1]*32+4) for j in pool0},'learned':learned,'oracle':rel}
    estimates['recency']={j:.5*estimates['empirical'][j]+.5*(features[j][2]*4+2)/8 for j in pool0}
    with torch.no_grad():estimates['drift_learned']={j:float(drift_model(torch.tensor(features[j])).clamp(.15,.995)) for j in pool0}
    estimates['calibrated_recency']={j:(1-alpha)*estimates['empirical'][j]+alpha*(features[j][2]*4+2)/8 for j in pool0}
    estimates['length_recency']={j:(1-by_length[int(features[j][1]*32)])*estimates['empirical'][j]+by_length[int(features[j][1]*32)]*(features[j][2]*4+2)/8 for j in pool0}
    estimates['shrunken_recency']={j:(1-shrink[int(features[j][1]*32)])*estimates['empirical'][j]+shrink[int(features[j][1]*32)]*(features[j][2]*4+2)/8 for j in pool0}
    estimates['stratified_recency']={}
    for j in pool0:
     e=estimates['empirical'][j];r=(features[j][2]*4+2)/8;weight=strat[int(features[j][1]*32),disagreement(e,r)];estimates['stratified_recency'][j]=(1-weight)*e+weight*r
    estimates['calibrated_mix']={j:(1-mix)*estimates['calibrated_recency'][j]+mix*estimates['drift_learned'][j] for j in pool0}
    estimates['length_mix']={j:(1-length_mix[int(features[j][1]*32)])*estimates['length_recency'][j]+length_mix[int(features[j][1]*32)]*estimates['drift_learned'][j] for j in pool0}
    estimates['continuous_recency']={j:(1-continuous[int(features[j][1]*32)])*estimates['empirical'][j]+continuous[int(features[j][1]*32)]*(features[j][2]*4+2)/8 for j in pool0}
    estimates['affine_recency']={j:max(.15,min(.995,affine[int(features[j][1]*32)][0]+affine[int(features[j][1]*32)][1]*estimates['length_recency'][j])) for j in pool0}
    estimates['robust_recency']={j:(1-robust_alpha)*estimates['empirical'][j]+robust_alpha*(features[j][2]*4+2)/8 for j in pool0}
    estimates['recency_affine_quarter']={j:.75*estimates['calibrated_recency'][j]+.25*estimates['affine_recency'][j] for j in pool0}
    estimates['disagreement_guarded']={j:estimates['calibrated_recency'][j] if abs(estimates['calibrated_recency'][j]-estimates['affine_recency'][j])>.15 else .75*estimates['calibrated_recency'][j]+.25*estimates['affine_recency'][j] for j in pool0}
    # More audit observations permit a modest affine contribution; short
    # histories lean toward the calibrated recency control.
    estimates['length_shrink_affine']={}
    for j in pool0:
     count0=int(features[j][1]*32);w0=.25*count0/(count0+8)
     estimates['length_shrink_affine'][j]=(1-w0)*estimates['calibrated_recency'][j]+w0*estimates['affine_recency'][j]
    estimates['sparse_prior']={}
    for j in pool0:
     n0=int(features[j][1]*32);w0=4/(4+n0)
     estimates['sparse_prior'][j]=(1-w0)*estimates['calibrated_recency'][j]+w0*.5
    estimates['weak_sparse_prior']={}
    for j in pool0:
     n0=int(features[j][1]*32);w0=1/(1+n0)
     estimates['weak_sparse_prior'][j]=(1-w0)*estimates['calibrated_recency'][j]+w0*.5
    estimates['adaptive_sparse_prior']={}
    for j in pool0:
     n0=int(features[j][1]*32);strength=2+4*abs(estimates['calibrated_recency'][j]-estimates['affine_recency'][j]);w0=strength/(strength+n0)
     estimates['adaptive_sparse_prior'][j]=(1-w0)*estimates['calibrated_recency'][j]+w0*.5
    estimates['mixed_sparse_prior']={j:.5*(estimates['sparse_prior'][j]+estimates['weak_sparse_prior'][j]) for j in pool0}
    # Prespecified shrinkage toward 0.5 only when estimators disagree.
    estimates['disagreement_shrink']={j:.5+(estimates['length_recency'][j]-.5)*(1-min(.6,2*abs(estimates['length_recency'][j]-estimates['drift_learned'][j]))) for j in pool0}
    estimates['calibrated_sparse']={}
    for j in pool0:
     n0=int(features[j][1]*32);mass,center=sparse_fit[n0]
     estimates['calibrated_sparse'][j]=(n0*estimates['calibrated_recency'][j]+mass*center)/(n0+mass)
    # Prespecified convex ensemble of prior strongest reliability estimators.
    estimates['robust_blend']={j:.5*estimates['recency_affine_quarter'][j]+.25*estimates['adaptive_sparse_prior'][j]+.25*estimates['robust_recency'][j] for j in pool0}
    estimates['sparse_guarded']={j:.75*estimates['calibrated_sparse'][j]+.25*estimates['sparse_prior'][j] for j in pool0}
    estimates['length_guarded']={j:.75*estimates['length_recency'][j]+.25*estimates['disagreement_shrink'][j] for j in pool0}
    estimates['sparse_consensus']={j:.5*estimates['sparse_guarded'][j]+.25*estimates['adaptive_sparse_prior'][j]+.25*estimates['calibrated_sparse'][j] for j in pool0}
    estimates['disagreement_sparse']={j:.75*estimates['disagreement_shrink'][j]+.25*estimates['sparse_prior'][j] for j in pool0}
    estimates['recency_affine_mean']={j:.5*(estimates['calibrated_recency'][j]+estimates['affine_recency'][j]) for j in pool0}
    for blend in (.25,.5):
     estimates['hybrid'+str(int(blend*100))]={j:(1-blend)*estimates['empirical'][j]+blend*learned[j] for j in pool0}
    estimates['tempered']={j:.5*estimates['sparse_consensus'][j]+.5*estimates['disagreement_sparse'][j] for j in pool0}
    estimates['length_consensus']={j:(1-int(features[j][1]*32)/(int(features[j][1]*32)+8))*estimates['disagreement_sparse'][j]+int(features[j][1]*32)/(int(features[j][1]*32)+8)*estimates['robust_blend'][j] for j in pool0}
    estimates['guarded_consensus']={j:(1-min(.5,abs(estimates['robust_blend'][j]-estimates['disagreement_sparse'][j])))*estimates['length_consensus'][j]+min(.5,abs(estimates['robust_blend'][j]-estimates['disagreement_sparse'][j]))*.5 for j in pool0}
    for mode in ('fixed','calibrated_sparse','recency_affine_quarter','robust_blend','sparse_consensus','disagreement_guarded','sparse_guarded','disagreement_sparse','tempered','length_consensus','guarded_consensus','oracle'):
     rs=estimates[mode];p=p0.clone();pool=pool0[:];selected=[]
     if mode in mae:mae[mode].extend(abs(rs[j]-rel[j]) for j in pool)
     for _ in range(2):
      with torch.no_grad():j=pool[int(policy(torch.stack([feat(p,k,target,rs[k]) for k in pool])).flatten().argmax())]
      pool.remove(j);selected.append(j);p=update(p,j,response[j],rs[j])
     q=marginal(p,target);res[mode].append((int(q.argmax())==row[target],float(((q-F.one_hot(torch.tensor(row[target]),9))**2).sum())))
     if mode=='guarded_consensus':
      evidence={**observed,**{j:response[j] for j in selected}};tables=hyp.tolist()
      full=prometheus.consensus(tables,evidence,target,max_errors=2)
      # Require evidence-only agreement and strong posterior agreement before limited fusion.
      keys=sorted(evidence);a=prometheus.consensus(tables,{j:evidence[j] for j in keys[::2]},target,max_errors=1);b=prometheus.consensus(tables,{j:evidence[j] for j in keys[1::2]},target,max_errors=1)
      v=full['value'];used=v is not None and full['confidence']>=.99 and v in (a['value'],b['value']) and int(q.argmax())==v
      qq=.85*q+.15*F.one_hot(torch.tensor(v),9) if used else q
      res.setdefault('prometheus_fused',[]).append((int(qq.argmax())==row[target],float(((qq-F.one_hot(torch.tensor(row[target]),9))**2).sum())))
      res.setdefault('prometheus_gate',[]).append((int(used),0.))
      # Same seven visible values, no table of hidden answers. Test noisy line votes
      # against a confidence-only control on the identical subset.
      vote=line_vote(evidence,target)
      vote_p=q.clone()
      control=q.clone()
      if vote is not None:
       vote_p=.85*q+.15*F.one_hot(torch.tensor(vote),9)
       control=.85*q+.15*F.one_hot(q.argmax(),9)
      for name,probability in [('native_phi', vote_p),('native_control', control)]:
       res.setdefault(name,[]).append((int(probability.argmax())==row[target],float(((probability-F.one_hot(torch.tensor(row[target]),9))**2).sum())))
      res.setdefault('native_used',[]).append((int(vote is not None),0.))
      res.setdefault('native_wrong',[]).append((int(vote is not None and vote!=row[target]),0.))
      # Transfer the actual observed evidence, not hidden targets, through frozen Eden.
      order=list(observed)+selected;vals=torch.tensor([[evidence[k] for k in order]])
      for noise in (0.,.1,.25):
       dec,_=transport.transport(vals,noise,seed*10000+episode_id)
       p_mem=(-2.1*(hyp[:,order[:5]]!=dec[0,:5]).sum(1).float()).softmax(0)
       for j,v0 in zip(selected,dec[0,5:]):p_mem=update(p_mem,j,int(v0),rs[j])
       q_mem=marginal(p_mem,target);name='eden_transport_'+str(noise)
       res.setdefault(name,[]).append((int(q_mem.argmax())==row[target],float(((q_mem-F.one_hot(torch.tensor(row[target]),9))**2).sum())))
       res.setdefault(name+'_exact',[]).append((int(torch.equal(dec,vals)),0.))
       if noise==0.:
        for method,prob in sample_reliability((-2.1*(hyp[:,order[:5]]!=dec[0,:5]).sum(1).float()).softmax(0),target,selected,rs,{j:int(v0) for j,v0 in zip(selected,dec[0,5:])},seed*100000+count*1000+episode_id).items():
         if method in ('phi_pinned','sobol','random'):
          res.setdefault('eden_'+method,[]).append((int(prob.argmax())==row[target],float(((prob-F.one_hot(torch.tensor(row[target]),9))**2).sum())))
     if mode=='calibrated_sparse':
      for method,qq in sample_reliability(p0,target,selected,rs,response,seed*100000+count*1000+episode_id).items():
       res.setdefault('phi_audit_'+method,[]).append((int(qq.argmax())==row[target],float(((qq-F.one_hot(torch.tensor(row[target]),9))**2).sum())))
   r=dict(protocol='omega-v96-native-memory-stress',robust_alpha=robust_alpha,sparse_fit=sparse_fit,length_mix=length_mix,mix=mix,recency_alpha=alpha,length_alpha=by_length,seed=seed,shift=label,corruption=count,n=256,results={k:dict(correct=sum(x[0] for x in v),brier=sum(x[1] for x in v)/len(v),reliability_mae=sum(mae[k])/len(mae[k]) if k in mae else 0) for k,v in res.items() if v},scope='fresh V96 native observation transport and actual PHI V1 sampler, explicit slots and no held labels; actual pinned Prometheus V31 consensus on native Omega tables and the same observed evidence, fixed 15% fusion when corroborated; additional disagreement shrinkage toward uncertainty; prespecified audit-length consensus of robust blend and disagreement sparse with changed channels fixtures with more extreme unseen and severe channels and fixed calibrated-sparse observation selections; 32 reliability draws per sampling arm, exact posterior point estimate control; bounded uniform uncertainty; learned regression on prior audited synthetic samples, true reliability supervised during training only; oracle at test is comparator; prespecified fixed shrinkage mixtures; no evaluation labels used to select mixtures; fresh episode and observation RNG; variable audit lengths and source reliability stationary, one shift, or reversal by episode; recency comparator')
   print(json.dumps(r),flush=True);reports.append(r)
 assert pin==hashlib.sha256(source.read_bytes()).hexdigest()
for p,pin in pins:assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
transport.verify()
pathlib.Path(out).write_text(json.dumps(reports,indent=2))