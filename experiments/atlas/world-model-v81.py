"""Atlas V6: delayed, missing and noisy synthetic feedback; compare bounded robust updates."""
import torch,random,json,pathlib,sys,hashlib,importlib
trust=importlib.import_module('adaptive-trust-v8')
from torch import nn
torch.set_num_threads(2)
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRU(1,16,batch_first=True);self.head=nn.Linear(16,1)
rng=random.Random(81100);n,T=256,64
ps=[];ys=[]
for i in range(n):
 rates=rng.sample([.05,.25,.45,.55,.75,.95],3);a=rng.randrange(6,26);b=rng.randrange(30,58)
 p=[rates[int(t>=a)+int(t>=b)] for t in range(T)];ps.append(p);ys.append([float(rng.random()<q) for q in p])
y=torch.tensor(ys);true=torch.tensor(ps)
source,available,labels,audited=trust.fixtures(y,81101);delay=3
learned_weights,trace=trust.weights(source,available,labels,y,audited)
predictive_weights,predictive_trace=trust.predictive(source,available,labels,y,audited)
x=torch.full((n,T),.5)
for t in range(delay,T):x[:,t]=torch.where(available[:,t-delay],labels[:,t-delay],.5)
# Budgeted audit allocation; probability of wrong feedback from learned source reliability.
# Matched audit budget, chronological delayed audit results; no future outcome access.
reports=[]
for seed in (31,47,59):
 p=next(root.rglob(f'atlas-v4-{seed}.pt'));pin=hashlib.sha256(p.read_bytes()).hexdigest()
 m=Model();m.load_state_dict(torch.load(p,weights_only=True));m.eval()
 with torch.no_grad():base=m.head(m.cell(x[:,:,None])[0]).squeeze(-1)
 results={}
 masks={}
 for mode in ('random','random_add','random_replace','utility','utility_add','utility_add_adaptive','utility_replace','utility_window','utility_replay','utility_replay32','utility_replay64','utility_replay48','utility_replay24','utility_window32','utility_window8','utility_replay8','utility_replay_ensemble','utility_replay_adaptive','utility_replay_normalized','utility_replay_drift','utility_replay_global','utility_replay_shrink','utility_replay_gain','utility_replay_shortprior','utility_replay_longprior','utility_replay_midprior','utility_replay_massprior','utility_replay_dual','utility_replay_agreement','utility_replay_damped','utility_replay_longonly','utility_replay_driftlong','utility_replay_balanced'):
  good=torch.ones(3)*2;bad=torch.ones(3)*2;chosen=torch.zeros_like(available);pred=[];bias=torch.zeros(n);used=torch.zeros(n,T);losses=torch.zeros(n,3);mass=torch.zeros(n,1);past=[]
  rr=torch.Generator().manual_seed(seed+81001)
  for t in range(T):
   k=t-5
   if k>=0:
    good*=.90;bad*=.90
    for s in range(3):
     q=chosen[:,k]&(source[:,k]==s);same=labels[:,k]==y[:,k]
     good[s]+=(q&same).sum();bad[s]+=(q&~same).sum()
   rel=good/(good+bad)
   if (mode.endswith('_add') or mode=='utility_add_adaptive') and k>=0:
    # Audited true labels correct previously consumed noisy feedback; only at audit arrival.
    gain=.15 if mode!='utility_add_adaptive' else (.1+.2*(1-rel[source[:,k]])).clamp(.1,.3)
    bias=(bias+gain*chosen[:,k].float()*(y[:,k]-labels[:,k])).clamp(-1.5,1.5)
   if mode.endswith('_replace') and k>=0:
    # Replace prior weighted gradient with audited label gradient, with decay for two elapsed steps.
    delta=(y[:,k]-pred[k])-used[:,k]
    bias=(bias+.2*.97**2*chosen[:,k].float()*delta).clamp(-1.5,1.5)
   j=t-3
   if j>=0:
    ids=torch.where(available[:,j])[0];score=torch.rand(n,generator=rr)
    if mode=='uncertain':score=rel[source[:,j]]*(1-rel[source[:,j]])/(good+bad)[source[:,j]]+score*.00001
    if mode=='risk':score=(1-rel[source[:,j]])+score*.00001
    if mode=='utility':
     # Audits that resolve consequential uncertainty near the decision boundary, plus exploration.
     p0=pred[j];near=(1-(1-p0)**3-.8).abs();variance=rel[source[:,j]]*(1-rel[source[:,j]])/(good+bad)[source[:,j]]
     score=(variance*100+.05*(1-rel[source[:,j]]))/(.05+near)+score*.02
    if '_' in mode:chosen[:,j]=masks[mode.split('_')[0]][:,j]
    else:
     ids=ids[score[ids].argsort(descending=True)[:min(24,len(ids))]];chosen[ids,j]=True
    weight=available[:,j]*((rel[source[:,j]]-.5)*2).clamp(.05,1)
    used[:,j]=weight*(labels[:,j]-pred[j]);bias=(.97*bias+.2*used[:,j]).clamp(-1.5,1.5)
    if mode in ('utility_replay64','utility_replay48','utility_replay24','utility_window','utility_replay','utility_replay32','utility_window32','utility_window8','utility_replay8','utility_replay_ensemble','utility_replay_adaptive','utility_replay_normalized','utility_replay_drift','utility_replay_global','utility_replay_shrink','utility_replay_gain','utility_replay_shortprior','utility_replay_longprior','utility_replay_midprior','utility_replay_massprior','utility_replay_dual','utility_replay_agreement','utility_replay_damped','utility_replay_longonly','utility_replay_driftlong','utility_replay_balanced') and k>=0:
     # Replay bounded stored contributions, replacing audited labels at arrival.
     if mode in ('utility_replay64','utility_replay48','utility_replay24','utility_replay','utility_replay32','utility_replay8','utility_replay_ensemble','utility_replay_adaptive','utility_replay_normalized','utility_replay_drift','utility_replay_global','utility_replay_shrink','utility_replay_gain','utility_replay_shortprior','utility_replay_longprior','utility_replay_midprior','utility_replay_massprior','utility_replay_dual','utility_replay_agreement','utility_replay_damped','utility_replay_longonly','utility_replay_driftlong','utility_replay_balanced'):used[:,k]=torch.where(chosen[:,k],y[:,k]-pred[k],used[:,k])
     bias=torch.zeros(n)
     if mode in ('utility_replay_ensemble','utility_replay_adaptive','utility_replay_normalized','utility_replay_drift','utility_replay_global','utility_replay_shrink','utility_replay_gain','utility_replay_shortprior','utility_replay_longprior','utility_replay_midprior','utility_replay_massprior','utility_replay_dual','utility_replay_agreement','utility_replay_damped','utility_replay_longonly','utility_replay_driftlong','utility_replay_balanced'):
      bs=[]
      for window in (8,16,32):
       b0=torch.zeros(n)
       for h in range(max(0,j-window+1),j+1):b0=(.97*b0+.2*used[:,h]).clamp(-1.5,1.5)
       bs.append(b0)
      stack=torch.stack(bs,1)
      if mode in ('utility_replay_adaptive','utility_replay_normalized','utility_replay_drift','utility_replay_global','utility_replay_shrink','utility_replay_gain','utility_replay_shortprior','utility_replay_longprior','utility_replay_midprior','utility_replay_massprior','utility_replay_dual','utility_replay_agreement','utility_replay_damped','utility_replay_longonly','utility_replay_driftlong','utility_replay_balanced'):
       if k>=0 and k<len(past):losses=.95*losses+.05*chosen[:,k,None].float()*(past[k]-y[:,k,None]).square()
       if mode in ('utility_replay_normalized','utility_replay_drift'):
        if k>=0:mass=.95*mass+.05*chosen[:,k,None].float()
        weights=(-8*losses/mass.clamp_min(.05)).softmax(1)
        if mode=='utility_replay_drift':
         # Recent versus older provisional residuals; no future truth used.
         recent=used[:,max(0,j-3):j+1].mean(1)
         older=used[:,max(0,j-15):max(1,j-3)].mean(1) if j>=4 else recent
         drift=(recent-older).abs().clamp(0,1)
         weights=weights*(1-drift[:,None])+torch.tensor([1.,0.,0.])[None]*drift[:,None]

       elif mode=='utility_replay_global':weights=(-20*losses.mean(0,keepdim=True)).softmax(1).expand(n,-1)
       elif mode=='utility_replay_shrink':weights=(-20*(.5*losses+.5*losses.mean(0,keepdim=True))).softmax(1)
       elif mode=='utility_replay_massprior':
        mass=.95*mass+.05*chosen[:,k,None].float()
        weights=(-8*losses/mass.clamp_min(.05)+torch.tensor([0.,1.,0.])[None]*(1-mass.clamp(0,1))).softmax(1)
       elif mode=='utility_replay_midprior':weights=(-20*losses+torch.tensor([0.,1.,0.])).softmax(1)
       elif mode=='utility_replay_longprior':weights=(-20*losses+torch.tensor([-.5,0.,.5])).softmax(1)
       elif mode=='utility_replay_shortprior':weights=(-20*losses+torch.tensor([.5,0.,-.5])).softmax(1)
       elif mode=='utility_replay_dual':weights=torch.tensor([.25,0.,.75])[None].expand(n,-1)
       elif mode=='utility_replay_agreement':
        # When short and long histories disagree, shrink the correction;
        # otherwise preserve the longer replay window.
        gap=(stack[:,0]-stack[:,2]).abs()
        short=(.25+.25*gap.clamp(0,1))
        weights=torch.stack((short,torch.zeros_like(short),1-short),1)
       elif mode=='utility_replay_damped':weights=torch.tensor([0.,.2,.8])[None].expand(n,-1)
       elif mode=='utility_replay_balanced':weights=torch.tensor([.125,.25,.625])[None].expand(n,-1)
       elif mode=='utility_replay_driftlong':
        gap=(stack[:,0]-stack[:,2]).abs();short=(gap-.1).clamp(0,.03125)
        weights=torch.stack((short,torch.zeros_like(short),1-short),1)
       elif mode=='utility_replay_longonly':weights=torch.tensor([0.,0.,1.])[None].expand(n,-1)
       elif mode=='utility_replay_gain':weights=(-20*losses).softmax(1)
       else:weights=(-20*losses).softmax(1)
       bias=(stack*weights).sum(1)
       if mode=='utility_replay_damped':bias=bias*.9
       if mode=='utility_replay_gain':bias=bias*(.5+.5*rel[source[:,j]])
       past.append((base[:,t,None]+stack).sigmoid())
      else:bias=stack.mean(1)
     else:
      for h in range(max(0,j-(63 if mode.endswith('64') else 47 if mode.endswith('48') else 23 if mode.endswith('24') else 31 if mode.endswith('32') else 7 if mode.endswith('8') else 15)),j+1):bias=(.97*bias+.2*used[:,h]).clamp(-1.5,1.5)
   if mode in ('utility_replay_adaptive','utility_replay_normalized','utility_replay_drift','utility_replay_global','utility_replay_shrink','utility_replay_gain','utility_replay_shortprior','utility_replay_longprior','utility_replay_midprior','utility_replay_massprior','utility_replay_dual','utility_replay_agreement','utility_replay_damped','utility_replay_longonly','utility_replay_driftlong','utility_replay_balanced') and len(past)==t:past.append((base[:,t,None]+bias[:,None]).sigmoid().expand(-1,3))
   pred.append((base[:,t]+bias).sigmoid())
  if '_' not in mode:masks[mode]=chosen.clone()
  else:assert torch.equal(chosen,masks[mode.split('_')[0]])
  pr=torch.stack(pred,1);q=1-(1-pr)**3;oracle=1-(1-true)**3
  results[mode]=dict(audits=int(chosen.sum()),wrong_audited=int((chosen&(labels!=y)).sum()),brier=float(((pr-y)**2).mean()),mae=float((pr-true).abs().mean()),regret=float((torch.maximum(oracle,torch.full_like(oracle,.8))-torch.where(q>.8,oracle,.8)).mean()))
  # Calibrate decisions on realized three-step outcomes from a separate stream partition.
  # Do not select using latent true probabilities or held outcomes.
  if mode in ('utility_replay_balanced','utility_replay_damped','utility_replay_longonly'):
   forecast=q[:,:-2];event=(y[:,:-2]+y[:,1:-1]+y[:,2:]>0).float()
   split=n//2;grid=(.65,.675,.7,.725,.75,.775,.8,.825,.85,.875,.9,.925,.95,.975)
   scores=[float(torch.where(forecast[:split]>v,event[:split],.8).mean()) for v in grid]
   selected=grid[max(range(len(grid)),key=lambda k:scores[k])]
   hold=forecast[split:];actual=event[split:]
   # Select a robust threshold using minimum utility over four calibration groups only.
   worst=[min(float(torch.where(forecast[j:j+32]>v,event[j:j+32],.8).mean()) for j in range(0,split,32)) for v in grid]
   robust=grid[max(range(len(grid)),key=lambda k:worst[k])]
   # Average utility and worst-group utility jointly on calibration only.
   balanced=grid[max(range(len(grid)),key=lambda k:.5*scores[k]+.5*worst[k])]
   conservative=grid[max(range(len(grid)),key=lambda k:.25*scores[k]+.75*worst[k])]
   # Compare fixed policy against confidence-shrunk calibrated decisions.
   shrink_threshold=.5*selected+.5*.8
   median_threshold=sorted([conservative,balanced,robust])[1]
   # Estimate the actual three-step event probability, using the first half only.
   # Collapse sparse bins towards the observed calibration base rate.
   bins=(forecast[:split]*10).long().clamp(max=9)
   mass=torch.bincount(bins.flatten(),minlength=10)
   wins=torch.bincount(bins.flatten(),weights=event[:split].flatten(),minlength=10)
   rate=(wins+16*event[:split].mean())/(mass+16)
   adj=rate[(hold*10).long().clamp(max=9)]
   results[mode].update(event_brier=float(((hold-actual)**2).mean()),
        binned_event_brier=float(((adj-actual)**2).mean()),
        binned_utility=float(torch.where(adj>.8,actual,.8).mean()))
   results[mode].update(decision_threshold=selected,decision_held_n=int(actual.numel()),fixed_held_utility=float(torch.where(hold>.8,actual,.8).mean()),calibrated_held_utility=float(torch.where(hold>selected,actual,.8).mean()),shrunken_held_utility=float(torch.where(hold>shrink_threshold,actual,.8).mean()),robust_threshold=robust,robust_held_utility=float(torch.where(hold>robust,actual,.8).mean()),balanced_threshold=balanced,balanced_held_utility=float(torch.where(hold>balanced,actual,.8).mean()),consensus_held_utility=float(torch.where(hold>max(conservative,balanced,robust),actual,.8).mean()),median_threshold=median_threshold,median_held_utility=float(torch.where(hold>median_threshold,actual,.8).mean()),conservative_held_utility=float(torch.where(hold>conservative,actual,.8).mean()))
 assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
 r=dict(seed=seed,results=results,scope='matched delayed synthetic audit budget; delayed audited-gradient replacement and corrections and fixed matched audit masks with matched 8-, 16-, 32-step and adaptive and fixed ensemble corrected and uncorrected replay within each selection family, not exact information gain; fresh independent synthetic environment, threshold shrinkage comparison with fresh variable change points and finer calibration threshold grid; decision threshold selected from separate realized-outcome stream partition, shared source audit policy limits independence')
 reports.append(r);print(json.dumps(r),flush=True)
(out/'report.json').write_text(json.dumps(reports,indent=2))