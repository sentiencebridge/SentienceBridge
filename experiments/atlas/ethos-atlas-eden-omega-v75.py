"""Bounded Atlas/Eden/Omega chain with frozen checkpoints and delayed synthetic feedback."""
import sys,pathlib,hashlib,json,random,itertools,torch,subprocess,importlib
trust=importlib.import_module('adaptive-trust-v8')
from torch import nn
torch.set_num_threads(2)
root=pathlib.Path(sys.argv[1]);atlas=pathlib.Path(sys.argv[2]);sys.path.insert(0,str(root))
from core_prototype_loader import Core
class Atlas(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRU(1,16,batch_first=True);self.head=nn.Linear(16,1)
 def forward(self,x):return self.head(self.cell(x)[0]).squeeze(-1).sigmoid()
c=Core();m=Atlas();p=next(atlas.rglob('atlas-v4-31.pt'));pin=hashlib.sha256(p.read_bytes()).hexdigest();m.load_state_dict(torch.load(p,weights_only=True));m.eval()
rng=random.Random(751001);n,T=128,48
matrices=[q for q in itertools.product(range(3),repeat=4) if (q[0]*q[3]-q[1]*q[2])%3]
random.Random(61001).shuffle(matrices);held=matrices[36:]
x=torch.zeros(n*T,9,10);x[:,:,9]=1;targets=[];truth=[];feedback=[]
for i in range(n):
 rates=rng.sample([.2,.4,.6,.8],2);switch=rng.randrange(8,42)
 for j in range(T):
  k=i*T+j;a,b,d,e=rng.choice(held);u,v=rng.randrange(3),rng.randrange(3)
  values=[3*((a*s+b*t+u)%3)+(d*s+e*t+v)%3 for s,t in itertools.product(range(3),repeat=2)]
  obs=rng.sample(range(9),5);target=rng.choice([q for q in range(9) if q not in obs]);clean=int(rng.random()<rates[int(j>=switch)])
  for z,h in enumerate(obs):x[k,h,9]=0;x[k,h,(values[h]+int(not clean and z==0))%9]=1
  targets.append(target);truth.append(values[target]);feedback.append(clean)
with torch.no_grad():
 raw=c.omega(x.flatten(1)).reshape(-1,9,9)[torch.arange(n*T),torch.tensor(targets)]
 correct=(raw.argmax(-1)==torch.tensor(truth)).reshape(n,T)
 fb=torch.tensor(feedback).reshape(n,T);h=torch.zeros(n,2,16);memory=[]
 for j in range(T):
  v=fb[:,j];a=torch.stack([(v==0).float(),(v==1).float(),(v==2).float(),torch.full((n,),float(j==0)),torch.full((n,),float(j!=0))],1)
  z=c.eden.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16);h=torch.where((c.eden.gate(a)>0)[:,:,None],z,h)
  memory.append(c.reader(torch.cat((h.flatten(1),torch.tensor([[0.,1.]]).expand(n,-1)),1)).argmax(1))
 decoded=torch.stack(memory,1);assert ((decoded>=0)&(decoded<=2)).all()
 def delayed(z):return torch.cat((torch.full((n,1),.5),z[:,:-1].float()),1)
 direct=m(delayed(fb)[:,:,None]);recalled=m(delayed(decoded)[:,:,None])
 # Outcome feedback is revealed only after the current prediction. Compare
 # adaptive readout against the same frozen prior, using a fixed threshold.
 source,available,labels,audited=trust.fixtures(correct.float(),751002);delay=3
 # Select at most eight audit requests per time step, by past signed audit reliability.
 requested=torch.zeros_like(available);audited=torch.zeros_like(available);good=torch.ones(3)*2;bad=good.clone();g=torch.Generator().manual_seed(751003)
 rows=[];verified=[]
 # Independent fixed per-stream schedule for verified-only certificate; no shared allocation feedback.
 schedules=[set(random.Random(751004+i).sample(range(T-5),6)) for i in range(n)]
 for t in range(T):
  k=t-5
  if k>=0:
   ids=torch.where(requested[:,k])[0].tolist()
   batch=[dict(id=f'{i}:{k}',source=int(source[i,k]),label=int(labels[i,k]),truth=int(correct[i,k]),tamper=(i*T+k)%11==0) for i in ids]
   if batch:
    raw_audit=subprocess.check_output(['node',str(pathlib.Path(__file__).with_name('ethos-audit-v1.mjs')),sys.argv[3]],input=json.dumps(batch),text=True,timeout=10)
    ok=json.loads(next(z.removeprefix('AUDIT_RESULT ') for z in raw_audit.splitlines() if z.startswith('AUDIT_RESULT ')))
    assert len(ok)==len(ids)
    for i,valid in zip(ids,ok):audited[i,k]=valid
    rows.extend(batch);verified.extend(ok)
   good*=.9;bad*=.9
   for s in range(3):
    q=audited[:,k]&(source[:,k]==s);same=labels[:,k]==correct[:,k].float()
    good[s]+=(q&same).sum();bad[s]+=(q&~same).sum()
  j=t-3
  if j>=0 and j+5<T:
   ids=[i for i in range(n) if j in schedules[i] and available[i,j]];requested[ids,j]=True
 assert verified==[not r['tamper'] for r in rows]
 learned,trace=trust.weights(source,available,labels,correct.float(),audited)
 predictive,predictive_trace=trust.predictive(source,available,labels,correct.float(),audited)
 wrong=labels!=correct.float()
 variants={}
 for mode in ('naive','weighted','adaptive_trust','predictive_trust','corrected_trust','replacement','weighted_replacement','selective_replacement','window','replay','window32','replay32','verified_only','confidence_replacement','moderate_replacement'):
  bias=torch.zeros(n);online=[];used=torch.zeros(n,T)
  for j in range(T):
   if j>=delay:
    k=j-delay;weight=available[:,k].float()
    if mode=='verified_only':weight=torch.zeros_like(weight)
    if mode=='confidence_replacement':weight=weight*(.5+.5*predictive[:,k])
    if mode=='moderate_replacement':weight=weight*(.75+.25*predictive[:,k])
    if mode=='weighted':weight=weight*.5
    if mode=='adaptive_trust':weight=learned[:,k]
    if mode in ('predictive_trust','corrected_trust','weighted_replacement','selective_replacement'):weight=predictive[:,k]
    used[:,k]=weight*(labels[:,k]-online[k]);bias=(.97*bias+.2*used[:,k]).clamp(-1.5,1.5)
   if mode=='corrected_trust' and j>=5:
    k=j-5;bias=(bias+.2*audited[:,k].float()*(correct[:,k].float()-labels[:,k])).clamp(-1.5,1.5)
   if mode in ('replacement','verified_only','confidence_replacement','moderate_replacement') and j>=5:
    k=j-5;bias=(bias+.2*.97**2*audited[:,k].float()*((correct[:,k].float()-online[k])-used[:,k])).clamp(-1.5,1.5)
   if mode in ('weighted_replacement','selective_replacement') and j>=5:
    k=j-5;mask=audited[:,k]
    if mode=='selective_replacement':mask=mask&(labels[:,k]!=correct[:,k].float())
    bias=(bias+.2*.97**2*mask.float()*((correct[:,k].float()-online[k])-used[:,k])).clamp(-1.5,1.5)
   if mode in ('window','replay','window32','replay32') and j>=5:
    k=j-5
    if mode in ('replay','replay32'):used[:,k]=torch.where(audited[:,k],correct[:,k].float()-online[k],used[:,k])
    bias=torch.zeros(n)
    for h in range(max(0,j-delay-(31 if mode.endswith('32') else 15)),j-delay+1):bias=(.97*bias+.2*used[:,h]).clamp(-1.5,1.5)
   base=torch.logit(recalled[:,j].clamp(.001,.999));online.append((base+bias).sigmoid())
  variants[mode]=torch.stack(online,1)
 variants['replay_replacement_mean']=.5*(variants['replay32']+variants['replacement'])
 variants['replay_replacement_min']=torch.minimum(variants['replay32'],variants['replacement'])
 variants['replay_verified_blend']=.9*variants['replay32']+.1*variants['verified_only']
 online=variants['adaptive_trust']
 result={}
 for name,keep in [('accept_all',torch.ones_like(correct)),('atlas_direct',direct>=.65),('atlas_eden',recalled>=.65),('naive_delayed',variants['naive']>=.65),('fixed_weight',variants['weighted']>=.65),('adaptive_trust',online>=.65),('predictive_trust',variants['predictive_trust']>=.65),('corrected_trust',variants['corrected_trust']>=.65),('replacement',variants['replacement']>=.65)]:
  result[name]={'accepted':int(keep.sum()),'correct_accepted':int((keep&correct).sum()),'n':n*T}
 # Select threshold on the first 32 independent streams, report on the remaining 32.
 # Empirical calibration only, not a statistical risk guarantee.
 thresholds=tuple(x/100 for x in range(50,91))
 chosen=None
 for th in thresholds:
  keep=variants['replacement'][:32]>=th
  count=int(keep.sum())
  if count>=100 and float((~correct[:32]&keep).sum())/count<=.075:
   chosen=th;break
 held=variants['replacement'][32:]>=chosen if chosen is not None else torch.zeros_like(correct[32:])
 # Independently report per-stream variability, not IID-binomial confidence.
 stream_risks=[float((~correct[i]&held[i-32]).sum())/int(held[i-32].sum()) for i in range(32,n) if held[i-32].any()]
 held_n=int(held.sum());held_hits=int((held&correct[32:]).sum())
 calibration=dict(threshold_grid=list(thresholds),calibration_target=.075,held_target=.10,stream_risks=stream_risks,threshold=chosen,calibration_streams=32,test_streams=32,accepted=held_n,correct=held_hits,n=(n-32)*T,risk=(held_n-held_hits)/held_n if held_n else None)
 # Select both a correction strategy and threshold on calibration streams only.
 # Report held coverage and risk even if it violates the target.
 choice=None
 for name in ('replacement','moderate_replacement','confidence_replacement','replay32','replay_replacement_mean','replay_replacement_min','replay_verified_blend','weighted_replacement','corrected_trust','selective_replacement','predictive_trust','replay','verified_only'):
  for th in thresholds:
   keep=variants[name][:32]>=th;count=int(keep.sum())
   if count>=100 and float((~correct[:32]&keep).sum())/count<=.075 and all(int(g.sum())>=20 and float((~correct[i:i+8]&g).sum())/int(g.sum())<=.12 for i,g in ((i,keep[i:i+8]) for i in range(0,32,8))):
    candidate=(count,name,th)
    if choice is None or candidate[0]>choice[0]:choice=candidate
 if choice:
  _,name,th=choice;keep=variants[name][32:]>=th;count=int(keep.sum());hits=int((keep&correct[32:]).sum())
  alternative=dict(strategy=name,threshold=th,accepted=count,correct=hits,n=(n-32)*T,risk=(count-hits)/count if count else None,groups=[dict(n=int(g.sum()),errors=int((~correct[32+i:40+i]&g).sum())) for i,g in ((i,keep[i:i+8]) for i in range(0,n-32,8))])
 else:alternative=dict(strategy=None,accepted=0,correct=0,n=(n-32)*T,risk=None)
 # V26: freeze strategy on first 16 streams, confirm on a separate 16 before held evaluation.
 # If confirmation fails, abstain instead of retuning on held streams.
 split_choice=None
 for name in ('replacement','moderate_replacement','confidence_replacement','replay32','replay_replacement_mean','replay_replacement_min','replay_verified_blend','weighted_replacement','corrected_trust','selective_replacement','predictive_trust','replay','verified_only'):
  for th in thresholds:
   keep=variants[name][:16]>=th;count=int(keep.sum())
   if count>=50 and float((~correct[:16]&keep).sum())/count<=.05 and all(int(g.sum())>=10 and float((~correct[k:k+4]&g).sum())/int(g.sum())<=.10 for k,g in ((k,keep[k:k+4]) for k in range(0,16,4))):
    if split_choice is None or count>split_choice[0]:split_choice=(count,name,th)
 confirm=dict(selection_risk_target=.05,confirmation_risk_target=.075,strategy=None,confirmed=False,accepted=0,correct=0,n=(n-32)*T,risk=None)
 if split_choice:
  _,name,th=split_choice;keep=variants[name][16:32]>=th;count=int(keep.sum());hits=int((keep&correct[16:32]).sum())
  accepted=count>=50 and (count-hits)/max(1,count)<=.075 and all(int(g.sum())>=10 and float((~correct[16+k:20+k]&g).sum())/int(g.sum())<=.12 for k,g in ((k,keep[k:k+4]) for k in range(0,16,4)))
  confirm.update(strategy=name,threshold=th,confirmation_n=count,confirmation_correct=hits,confirmed=accepted)
  if accepted:
   keep=variants[name][32:]>=th;count=int(keep.sum());hits=int((keep&correct[32:]).sum())
   confirm.update(accepted=count,correct=hits,risk=(count-hits)/count if count else None)
 # Replication of V33's fixed verified-only threshold: no selection or
 # retuning on this fresh environment. Keep the original policy separate.
 fixed_verified={}
 for name,lo,hi in (("selection",0,16),("confirmation",16,32),("held",32,n)):
  keep=variants["verified_only"][lo:hi]>=.76;cnt=int(keep.sum());hits=int((keep&correct[lo:hi]).sum())
  fixed_verified[name]=dict(n=(hi-lo)*T,accepted=cnt,correct=hits,risk=(cnt-hits)/cnt if cnt else None)
 # Prespecified stricter fixed policy, evaluated by whole streams.
 strict_fixed={}
 for name,lo,hi in (('selection',0,16),('confirmation',16,32),('held',32,n)):
  keep=variants['verified_only'][lo:hi]>=.85
  hit=int((keep&correct[lo:hi]).sum());total=int(keep.sum())
  strict_fixed[name]=dict(accepted=total,correct=hit,n=(hi-lo)*T,risk=(total-hit)/total if total else None)
 # Whole-stream risk audit: no independence claim for individual time steps.
 stream_audit=[]
 for i in range(32,n):
  mask=variants['verified_only'][i]>=.76;num=int(mask.sum());err=int((mask&~correct[i]).sum());stream_audit.append(dict(accepted=num,errors=err))
 # Prespecified selective risk/coverage curve, not a fitted calibration.
 curve=[]
 for threshold in (.5,.6,.7,.8,.9):
  keep=variants['replacement']>=threshold
  accepted=int(keep.sum());hits=int((keep&correct).sum())
  curve.append(dict(threshold=threshold,accepted=accepted,correct=hits,coverage=accepted/(n*T),risk=(accepted-hits)/accepted if accepted else None))
 # Fit mixture weight on the first 32 streams only; evaluate on disjoint held streams.
 weights=[i/10 for i in range(11)]
 weight=min(weights,key=lambda a:float(((a*variants['replay32'][:32]+(1-a)*variants['replacement'][:32]-correct[:32].float())**2).mean()))
 held_blend=weight*variants['replay32'][32:]+(1-weight)*variants['replacement'][32:]
 # Independently compare minimax blend across disjoint calibration groups.
 worst_weight=min(weights,key=lambda a:max(float(((a*variants['replay32'][i:i+8]+(1-a)*variants['replacement'][i:i+8]-correct[i:i+8].float())**2).mean()) for i in range(0,32,8)))
 worst_blend=worst_weight*variants['replay32'][32:]+(1-worst_weight)*variants['replacement'][32:]
 # Compare fixed replacement independently of calibration selection.
 # Calibrate a scalar logit offset using only the initial stream partition.
 offsets=[i/10 for i in range(-24,25)]
 logits=torch.logit(variants['replacement'].clamp(.001,.999))
 offset=min(offsets,key=lambda a:float(((torch.sigmoid(logits[:32]+a)-correct[:32].float())**2).mean()))
 held_offset=torch.sigmoid(logits[32:]+offset)
 scale,affine_offset=min(((a,b) for a in (.25,.5,.75,1.,1.25,1.5) for b in offsets),key=lambda ab:float(((torch.sigmoid(logits[:32]*ab[0]+ab[1])-correct[:32].float())**2).mean()))
 held_affine=torch.sigmoid(logits[32:]*scale+affine_offset)
 robust_scale,robust_offset=min(((a,b) for a in (.5,.75,1.,1.25,1.5) for b in offsets),key=lambda ab:max(float(((torch.sigmoid(logits[i:i+8]*ab[0]+ab[1])-correct[i:i+8].float())**2).mean()) for i in range(0,32,8)))
 held_robust=torch.sigmoid(logits[32:]*robust_scale+robust_offset)
 held_consensus=.5*held_affine+.5*held_robust
 held_mix=dict(consensus_affine_brier=float(((held_consensus-correct[32:].float())**2).mean()),robust_scale=robust_scale,robust_offset=robust_offset,robust_affine_brier=float(((held_robust-correct[32:].float())**2).mean()),affine_scale=scale,affine_offset=affine_offset,affine_brier=float(((held_affine-correct[32:].float())**2).mean()),offset=offset,offset_brier=float(((held_offset-correct[32:].float())**2).mean()),replacement_brier=float(((variants['replacement'][32:]-correct[32:].float())**2).mean()),worst_weight=worst_weight,worst_brier=float(((worst_blend-correct[32:].float())**2).mean()),weight=weight,n=int(correct[32:].numel()),frozen_brier=float(((recalled[32:]-correct[32:].float())**2).mean()),equal_brier=float(((variants['replay_replacement_mean'][32:]-correct[32:].float())**2).mean()),selected_brier=float(((held_blend-correct[32:].float())**2).mean()))
 r={'held_mix':held_mix,'stream_max_errors':max(v['errors'] for v in stream_audit),'stream_error_count':sum(v['errors']>0 for v in stream_audit),'stream_nonempty_count':sum(v['accepted']>0 for v in stream_audit),'stream_audit_v37':stream_audit,'strict_fixed_v36':strict_fixed,'fixed_verified_v33':fixed_verified,'verified_blend_brier':float(((variants['replay_verified_blend']-correct.float())**2).mean()),'conservative_brier':float(((variants['replay_replacement_min']-correct.float())**2).mean()),'ensemble_brier':float(((variants['replay_replacement_mean']-correct.float())**2).mean()),'protocol':'ethos-atlas-eden-omega-v69','split_confirmation':confirm,'memory_feedback_correct':int((decoded==fb).sum()),'memory_feedback_n':n*T,'atlas_probability_parity_mae':float((direct-recalled).abs().mean()),'frozen_brier':float(((recalled-correct.float())**2).mean()),'feedback_available':int(available.sum()),'audit_requests':len(rows),'audits_accepted':sum(verified),'verified_audits':sum(verified),'rejected_audits':len(verified)-sum(verified),'trust_end':trace[-1],'predictive_end':predictive_trace[-1],'weighted_replacement_brier':float(((variants['weighted_replacement']-correct.float())**2).mean()),'selective_replacement_brier':float(((variants['selective_replacement']-correct.float())**2).mean()),'window32_brier':float(((variants['window32']-correct.float())**2).mean()),'replay32_brier':float(((variants['replay32']-correct.float())**2).mean()),'window_brier':float(((variants['window']-correct.float())**2).mean()),'replay_brier':float(((variants['replay']-correct.float())**2).mean()),'moderate_replacement_brier':float(((variants['moderate_replacement']-correct.float())**2).mean()),'confidence_replacement_brier':float(((variants['confidence_replacement']-correct.float())**2).mean()),'verified_only_brier':float(((variants['verified_only']-correct.float())**2).mean()),'replacement_brier':float(((variants['replacement']-correct.float())**2).mean()),'corrected_brier':float(((variants['corrected_trust']-correct.float())**2).mean()),'predictive_brier':float(((variants['predictive_trust']-correct.float())**2).mean()),'fixed_brier':float(((variants['weighted']-correct.float())**2).mean()),'feedback_wrong':int((available&wrong).sum()),'naive_brier':float(((variants['naive']-correct.float())**2).mean()),'adaptive_brier':float(((online-correct.float())**2).mean()),'results':result,'selective_curve':curve,'held_calibration':calibration,'held_strategy_calibration':alternative,'scope':'frozen neural chain, synthetic delayed clean/corrupt labels; per-stream bounded online bias with verified delayed label correction, missing and noisy correctness labels delayed three steps; independent fixed per-stream bounded synthetic auditor signed records verified by pinned Ethos; actual signature verification at audit arrival before trust update; synthetic truth remains supplied; no real-world truth guarantee, heuristic threshold not calibrated; fresh synthetic environment and audit RNG; recommendation only'}
 assert c.pins==[hashlib.sha256(q.read_bytes()).hexdigest() for q in c.paths] and pin==hashlib.sha256(p.read_bytes()).hexdigest()
 # Independent confirmation streams: select threshold on first partition only.
 import math
 def upper(k,m,alpha=.05):
  if m==0 or k==m:return 1.
  lo,hi=0.,1.
  for _ in range(45):
   p=(lo+hi)/2
   cdf=sum(math.comb(m,i)*p**i*(1-p)**(m-i) for i in range(k+1))
   if cdf>alpha:lo=p
   else:hi=p
  return hi
 def stream_stats(v,lo,hi,th):
  mask=v[lo:hi]>=th;errs=(mask&~correct[lo:hi]).any(1)
  return dict(streams=hi-lo,nonempty_streams=int(mask.any(1).sum()),error_streams=int(errs.sum()),accepted=int(mask.sum()),upper95=upper(int(errs.sum()),hi-lo))
 v=variants['verified_only'];options=[(stream_stats(v,0,32,th),th) for th in (.7,.75,.8,.85,.9,.95,.97,.99)]
 options=[(a,th) for a,th in options if a['accepted']>=50 and a['error_streams']==0]
 if options:
  _,th=max(options,key=lambda x:x[0]['accepted']);cs=stream_stats(v,32,80,th)
  r['stream_certificate']=dict(threshold=th,confirmation=cs,confirmed=cs['upper95']<=.10 and cs['nonempty_streams']>=32,held=stream_stats(v,80,n,th),scope='unconditional any accepted error per stream; independent fixed audit schedules and frozen model for verified-only, conditional on synthetic environment; nonempty coverage separately required; not deployment authority')
 else:r['stream_certificate']=dict(confirmed=False,reason='no eligible selection threshold')
 # Independently evaluate a prespecified one-answer-per-stream policy:
 # first eligible prediction only; risk among accepted streams and coverage reported separately.
 def one_answer(v,lo,hi,th):
  mask=v[lo:hi]>=th;eligible=mask.any(1);first=mask.int().argmax(1);hit=correct[lo:hi][torch.arange(hi-lo),first]
  n=int(eligible.sum());errors=int((eligible&~hit).sum())
  return dict(streams=hi-lo,accepted=n,errors=errors,coverage=n/(hi-lo),conditional_upper95=upper(errors,n),unconditional_upper95=upper(errors,hi-lo))
 cand=[(one_answer(v,0,32,th),th) for th in (.7,.75,.8,.85,.9,.95)]
 cand=[(a,th) for a,th in cand if a['accepted']>=12 and a['errors']==0]
 if cand:
  _,th=max(cand,key=lambda x:x[0]['accepted']);cs=one_answer(v,32,80,th)
  r['one_answer_certificate']=dict(threshold=th,confirmation=cs,confirmed=cs['conditional_upper95']<=.10 and cs['accepted']>=29,held=one_answer(v,80,n,th),scope='conditional risk on first eligible answer per independent synthetic stream; fixed threshold from separate selection; no real-world guarantee')
 else:r['one_answer_certificate']=dict(confirmed=False,reason='no eligible selection policy')
 # Prespecified evidence-only gate: one response per stream, require agreement
 # between verified-only and frozen neural confidence before considering a response.
 gated=torch.where((v-recalled).abs()<=.10,torch.minimum(v,recalled),torch.zeros_like(v))
 choices=[(one_answer(gated,0,32,th),th) for th in (.7,.75,.8,.85,.9)]
 choices=[(a,th) for a,th in choices if a['accepted']>=12 and a['errors']==0]
 if choices:
  _,th=max(choices,key=lambda x:x[0]['accepted']);cs=one_answer(gated,32,80,th)
  r['agreement_certificate']=dict(threshold=th,confirmation=cs,confirmed=cs['conditional_upper95']<=.10 and cs['accepted']>=29,held=one_answer(gated,80,n,th),scope='synthetic independent streams; first eligible answer only')
 else:r['agreement_certificate']=dict(confirmed=False,reason='no eligible selection policy')
 # Prespecified stricter agreement gate, independent selection/confirmation/hold.
 stricter=torch.where((v-recalled).abs()<=.04,torch.minimum(v,recalled),torch.zeros_like(v))
 choices=[(one_answer(stricter,0,32,th),th) for th in (.7,.75,.8,.85,.9,.95)]
 choices=[(a,th) for a,th in choices if a['accepted']>=12 and a['errors']==0]
 if choices:
  _,th=max(choices,key=lambda x:x[0]['accepted']);cs=one_answer(stricter,32,80,th)
  r['strict_agreement_certificate']=dict(threshold=th,confirmation=cs,confirmed=cs['conditional_upper95']<=.10 and cs['accepted']>=29,held=one_answer(stricter,80,n,th))
 else:r['strict_agreement_certificate']=dict(confirmed=False,reason='no eligible selection policy')
 # Fixed threshold first-answer policy; no threshold selection from the held set.
 r['fixed_policy_certificate']={}
 for threshold in (.8,.825,.85,.875,.9,.925,.95,.975):
  cs=one_answer(stricter,32,80,threshold)
  r['fixed_policy_certificate'][str(threshold)]=dict(confirmation=cs,confirmed=cs['conditional_upper95']<=.10 and cs['accepted']>=29,held=one_answer(stricter,80,n,threshold))
 # Hold out by stream. Assess confidence on the hardest and easiest neural
 # outputs using only the first 32 streams to fit a smoothed correctness rate.
 top=raw.softmax(-1).topk(2,dim=1).values
 margin=(top[:,0]-top[:,1]).reshape(n,T)
 bins=(margin*10).long().clamp(max=9)
 calibration=bins[:32].flatten()
 mass=torch.bincount(calibration,minlength=10)
 wins=torch.bincount(calibration,weights=correct[:32].float().flatten(),minlength=10)
 rates=(wins+12*correct[:32].float().mean())/(mass+12)
 extra=rates[bins[32:]]
 combined=.5*(extra+held_consensus)
 score=lambda prob:float(((prob-correct[32:].float())**2).mean())
 r['margin_evaluation']=dict(n=correct[32:].numel(),consensus=score(held_consensus),
     margin=score(extra),blend=score(combined),affine=score(held_affine),
     frozen=score(recalled[32:]),confirmed=bool(confirm['confirmed']),authority=False)
 print(json.dumps(r),flush=True)
