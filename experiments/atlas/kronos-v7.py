"""Kronos V1: frozen integrated chain plus real Genesis decoder; synthetic adapter."""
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
rng=random.Random(405001);n,T=64,48
matrices=[q for q in itertools.product(range(3),repeat=4) if (q[0]*q[3]-q[1]*q[2])%3]
random.Random(61001).shuffle(matrices);held=matrices[36:]
x=torch.zeros(n*T,9,10);x[:,:,9]=1;targets=[];truth=[];feedback=[]
for i in range(n):
 rates=rng.sample([.2,.4,.6,.8],2);switch=rng.randrange(16,33)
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
 source,available,labels,audited=trust.fixtures(correct.float(),405002);delay=3
 # Select at most eight audit requests per time step, by past signed audit reliability.
 requested=torch.zeros_like(available);audited=torch.zeros_like(available);good=torch.ones(3)*2;bad=good.clone();g=torch.Generator().manual_seed(405003)
 rows=[];verified=[]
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
   rel=good/(good+bad);ids=torch.where(available[:,j])[0];score=(1-rel[source[:,j]])/(.1+(recalled[:,j]-.65).abs())+torch.rand(n,generator=g)*.01
   ids=ids[score[ids].argsort(descending=True)[:8]];requested[ids,j]=True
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
 stream_risks=[float((~correct[i]&held[i-32]).sum())/int(held[i-32].sum()) for i in range(32,64) if held[i-32].any()]
 held_n=int(held.sum());held_hits=int((held&correct[32:]).sum())
 calibration=dict(threshold_grid=list(thresholds),calibration_target=.075,held_target=.10,stream_risks=stream_risks,threshold=chosen,calibration_streams=32,test_streams=32,accepted=held_n,correct=held_hits,n=32*T,risk=(held_n-held_hits)/held_n if held_n else None)
 # Select both a correction strategy and threshold on calibration streams only.
 # Report held coverage and risk even if it violates the target.
 choice=None
 for name in ('replacement','moderate_replacement','confidence_replacement','replay32','weighted_replacement','corrected_trust','selective_replacement','predictive_trust','replay','verified_only'):
  for th in thresholds:
   keep=variants[name][:32]>=th;count=int(keep.sum())
   if count>=100 and float((~correct[:32]&keep).sum())/count<=.075 and all(int(g.sum())>=20 and float((~correct[i:i+8]&g).sum())/int(g.sum())<=.12 for i,g in ((i,keep[i:i+8]) for i in range(0,32,8))):
    candidate=(count,name,th)
    if choice is None or candidate[0]>choice[0]:choice=candidate
 if choice:
  _,name,th=choice;keep=variants[name][32:]>=th;count=int(keep.sum());hits=int((keep&correct[32:]).sum())
  alternative=dict(strategy=name,threshold=th,accepted=count,correct=hits,n=32*T,risk=(count-hits)/count if count else None,groups=[dict(n=int(g.sum()),errors=int((~correct[32+i:40+i]&g).sum())) for i,g in ((i,keep[i:i+8]) for i in range(0,32,8))])
 else:alternative=dict(strategy=None,accepted=0,correct=0,n=32*T,risk=None)
 # V26: freeze strategy on first 16 streams, confirm on a separate 16 before held evaluation.
 # If confirmation fails, abstain instead of retuning on held streams.
 split_choice=None
 for name in ('replacement','moderate_replacement','confidence_replacement','replay32','weighted_replacement','corrected_trust','selective_replacement','predictive_trust','replay','verified_only'):
  for th in thresholds:
   keep=variants[name][:16]>=th;count=int(keep.sum())
   if count>=50 and float((~correct[:16]&keep).sum())/count<=.05 and all(int(g.sum())>=10 and float((~correct[k:k+4]&g).sum())/int(g.sum())<=.10 for k,g in ((k,keep[k:k+4]) for k in range(0,16,4))):
    if split_choice is None or count>split_choice[0]:split_choice=(count,name,th)
 confirm=dict(selection_risk_target=.05,confirmation_risk_target=.075,strategy=None,confirmed=False,accepted=0,correct=0,n=32*T,risk=None)
 if split_choice:
  _,name,th=split_choice;keep=variants[name][16:32]>=th;count=int(keep.sum());hits=int((keep&correct[16:32]).sum())
  accepted=count>=50 and (count-hits)/max(1,count)<=.075 and all(int(g.sum())>=10 and float((~correct[16+k:20+k]&g).sum())/int(g.sum())<=.12 for k,g in ((k,keep[k:k+4]) for k in range(0,16,4)))
  confirm.update(strategy=name,threshold=th,confirmation_n=count,confirmation_correct=hits,confirmed=accepted)
  if accepted:
   keep=variants[name][32:]>=th;count=int(keep.sum());hits=int((keep&correct[32:]).sum())
   confirm.update(accepted=count,correct=hits,risk=(count-hits)/count if count else None)
 # Prespecified selective risk/coverage curve, not a fitted calibration.
 curve=[]
 for threshold in (.5,.6,.7,.8,.9):
  keep=variants['replacement']>=threshold
  accepted=int(keep.sum());hits=int((keep&correct).sum())
  curve.append(dict(threshold=threshold,accepted=accepted,correct=hits,coverage=accepted/(n*T),risk=(accepted-hits)/accepted if accepted else None))
 r={'protocol':'ethos-atlas-eden-omega-v30','split_confirmation':confirm,'memory_feedback_correct':int((decoded==fb).sum()),'memory_feedback_n':n*T,'atlas_probability_parity_mae':float((direct-recalled).abs().mean()),'frozen_brier':float(((recalled-correct.float())**2).mean()),'feedback_available':int(available.sum()),'audit_requests':len(rows),'audits_accepted':sum(verified),'verified_audits':sum(verified),'rejected_audits':len(verified)-sum(verified),'trust_end':trace[-1],'predictive_end':predictive_trace[-1],'weighted_replacement_brier':float(((variants['weighted_replacement']-correct.float())**2).mean()),'selective_replacement_brier':float(((variants['selective_replacement']-correct.float())**2).mean()),'window32_brier':float(((variants['window32']-correct.float())**2).mean()),'replay32_brier':float(((variants['replay32']-correct.float())**2).mean()),'window_brier':float(((variants['window']-correct.float())**2).mean()),'replay_brier':float(((variants['replay']-correct.float())**2).mean()),'moderate_replacement_brier':float(((variants['moderate_replacement']-correct.float())**2).mean()),'confidence_replacement_brier':float(((variants['confidence_replacement']-correct.float())**2).mean()),'verified_only_brier':float(((variants['verified_only']-correct.float())**2).mean()),'replacement_brier':float(((variants['replacement']-correct.float())**2).mean()),'corrected_brier':float(((variants['corrected_trust']-correct.float())**2).mean()),'predictive_brier':float(((variants['predictive_trust']-correct.float())**2).mean()),'fixed_brier':float(((variants['weighted']-correct.float())**2).mean()),'feedback_wrong':int((available&wrong).sum()),'naive_brier':float(((variants['naive']-correct.float())**2).mean()),'adaptive_brier':float(((online-correct.float())**2).mean()),'results':result,'selective_curve':curve,'held_calibration':calibration,'held_strategy_calibration':alternative,'scope':'frozen neural chain, synthetic delayed clean/corrupt labels; per-stream bounded online bias with verified delayed label correction, missing and noisy correctness labels delayed three steps; decision-boundary prioritized budgeted synthetic auditor signed records verified by pinned Ethos; actual signature verification at audit arrival before trust update; synthetic truth remains supplied; no real-world truth guarantee, heuristic threshold not calibrated; fresh synthetic environment and audit RNG; recommendation only'}
 assert c.pins==[hashlib.sha256(q.read_bytes()).hexdigest() for q in c.paths] and pin==hashlib.sha256(p.read_bytes()).hexdigest()
 # Deterministic adapter translates the predicted symbol, never the truth, into
 # a known location word. The neural decoder must generate the response.
 # This is a narrow interface test, not learned symbol-to-language alignment.
 sys.path.insert(0,str(pathlib.Path(sys.argv[4]).resolve()/"genesis"))
 from generative_v147 import LM,words,NAMES
 gpath=next(pathlib.Path(sys.argv[5]).rglob("vocab-11503.pt"))
 gpin=hashlib.sha256(gpath.read_bytes()).hexdigest()
 ck=torch.load(gpath,weights_only=True);vocab=ck["vocab"];ix={w:i for i,w in enumerate(vocab)}
 gen=LM(len(vocab),ck["dim"],ck["context"]);gen.load_state_dict(ck["state"]);gen.eval()
 places=("grove","river","tower","forest","orchard","harbor","meadow","canyon","garden")
 assert all(w in ix for w in places)
 def enc(q):return [ix[w] for w in words(q)]
 def render(name,symbol,form=0):
  loc=places[symbol];q=(f"{name} is at the {loc}. tell me where {name} is now.",f"{name} is at the {loc}. where is {name} now?",f"{name} is at the {loc}. where is {name}?")[form]
  ids=[2]+enc(q)+[3];out=[]
  for _ in range(24):
   logits=gen(torch.tensor([ids[-ck["context"]:]]))[0,-1].clone();logits[:4]=-float("inf")
   token=int(logits.argmax());out.append(token)
   if token==4:break
   ids.append(token)
  return out
 def expected(name,symbol):return enc(f"{name} is now at the {places[symbol]}.")+[4]
 # Fixed sample from held streams; all variants see the same 96 examples.
 sample=random.Random(405004).sample(range(32*T,48*T),96)
 pred=raw.argmax(-1).tolist()
 risk=variants["replay32"].flatten()
 report={"n":len(sample),"neural_correct":0,"genesis_faithful":0,"end_to_end_correct":0,"oracle_language_correct":0,"no_reasoning_correct":0,"diagnostic_accepted":0,"diagnostic_correct":0,"strict_accepted":0,"strict_correct":0}
 for k in sample:
  name=NAMES[k%len(NAMES)];p0=pred[k];truth0=truth[k];answer=render(name,p0)
  good=answer==expected(name,truth0)
  report["neural_correct"]+=int(p0==truth0)
  report["genesis_faithful"]+=int(answer==expected(name,p0))
  report["end_to_end_correct"]+=int(good)
  report["oracle_language_correct"]+=int(render(name,truth0)==expected(name,truth0))
  report["no_reasoning_correct"]+=int(render(name,0)==expected(name,truth0))
  # Fixed diagnostic policy is not promoted; strict independent confirmation
  # from the original chain governs any accepted result.
  if risk[k]>=.65:
   report["diagnostic_accepted"]+=1;report["diagnostic_correct"]+=int(good)
  if confirm["confirmed"] and variants[confirm["strategy"]].flatten()[k]>=confirm["threshold"]:
   report["strict_accepted"]+=1;report["strict_correct"]+=int(good)
 # Bounded retry: check only against the predicted symbol, not held truth.
 # The original risk gate is unchanged; never substitute a templated answer.
 def verified_render(name,symbol):
  for form in range(3):
   answer=render(name,symbol,form)
   if answer==expected(name,symbol):return answer,form+1
  return None,3
 def assess(indices):
  m={"n":len(indices),"single_faithful":0,"single_correct":0,"retry_faithful":0,"retry_correct":0,"retry_calls":0,"strict_accepted":0,"strict_correct":0}
  for k in indices:
   name=NAMES[k%len(NAMES)];symbol=pred[k];actual=truth[k]
   first=render(name,symbol);ans,calls=verified_render(name,symbol)
   m["single_faithful"]+=int(first==expected(name,symbol))
   m["single_correct"]+=int(first==expected(name,actual))
   m["retry_calls"]+=calls;m["retry_faithful"]+=int(ans is not None)
   m["retry_correct"]+=int(ans==expected(name,actual))
   if ans is not None and confirm["confirmed"] and variants[confirm["strategy"]].flatten()[k]>=confirm["threshold"]:
    m["strict_accepted"]+=1;m["strict_correct"]+=int(ans==expected(name,actual))
  assert m["retry_faithful"]>=m["single_faithful"]
  return m
 fresh=random.Random(405005).sample(range(48*T,n*T),96)
 r["kronos_v2_matched"]=assess(sample);r["kronos_v2_disjoint"]=assess(fresh)
 assert gpin==hashlib.sha256(gpath.read_bytes()).hexdigest()
 # Prometheus V28 runtime searches a predeclared affine candidate library.
 # Candidate family is known to the experiment designer; no held labels enter search.
 sys.path.insert(0,str(pathlib.Path(sys.argv[6]).resolve()/"experiments/prometheus"))
 search=importlib.import_module("runtime-v28")
 tables=[tuple(3*((a*u+b*v+c0)%3)+(d*u+e*v+f0)%3 for u,v in itertools.product(range(3),repeat=2))
         for a,b,d,e in matrices for c0,f0 in itertools.product(range(3),repeat=2)]
 assert len(tables)==432
 def symbolic(k):
  obs={h:int(x[k,h,:9].argmax()) for h in range(9) if x[k,h,9]==0}
  return search.consensus(tables,obs,targets[k],budget=432,max_errors=1)
 # Cognitive Lab uses at most one fixed past example per stream; selection
 # and confirmation streams are disjoint from final evaluation streams.
 def history(start,stop):
  history_rows=[]
  for stream in range(start,stop):
   k=stream*T+T-1;d=symbolic(k);value=d["value"] if d["value"] is not None and d["confidence"]==1. else pred[k]
   ident=f"stream{stream}";digest=hashlib.sha256(bytes(x[stream*T:(stream+1)*T].flatten().to(torch.uint8).tolist())).hexdigest()
   history_rows.append(dict(group="a" if stream%2==0 else "b",sampleId=ident,streamId=ident,originId=ident,evidenceSha256=digest,confidence=float(risk[k]),correct=value==truth[k]))
  return history_rows
 payload=dict(cal=history(0,16),confirmation=history(16,32))
 audit_output=subprocess.check_output(["node",str(pathlib.Path(sys.argv[7]).resolve()),str(pathlib.Path(sys.argv[8]).resolve())],input=json.dumps(payload),text=True,timeout=15)
 cog=json.loads(next(line.removeprefix("KRONOS_COG ") for line in audit_output.splitlines() if line.startswith("KRONOS_COG ")))
 assert cog["action"] in ("abstain","review-supported") and cog["guarantee"] is False
 def evaluate_integration(indices):
  m=dict(n=len(indices),neural_correct=0,search_available=0,search_correct=0,hybrid_correct=0,search_examined=0,neural_language_correct=0,hybrid_language_correct=0,hybrid_faithful=0,cognitive_accepted=0,strict_accepted=0,strict_correct=0)
  for k in indices:
   d=symbolic(k);p0=pred[k];actual=truth[k];name=NAMES[k%len(NAMES)]
   v=d["value"];choose=v if v is not None and d["confidence"]==1. else p0
   old,_=verified_render(name,p0);new,_=verified_render(name,choose)
   m["neural_correct"]+=int(p0==actual);m["search_available"]+=int(v is not None);m["search_correct"]+=int(v==actual)
   m["hybrid_correct"]+=int(choose==actual);m["search_examined"]+=d["examined"]
   m["neural_language_correct"]+=int(old==expected(name,actual));m["hybrid_language_correct"]+=int(new==expected(name,actual));m["hybrid_faithful"]+=int(new is not None)
   cog_ok=cog["action"]=="review-supported" and new is not None
   m["cognitive_accepted"]+=int(cog_ok)
   if cog_ok and confirm["confirmed"] and variants[confirm["strategy"]].flatten()[k]>=confirm["threshold"]:
    m["strict_accepted"]+=1;m["strict_correct"]+=int(new==expected(name,actual))
  return m
 r["kronos_v3_first"]=evaluate_integration(sample);r["kronos_v3_second"]=evaluate_integration(fresh);r["cognitive_runtime"]=cog
 # Compare the candidate only in a shadow diagnostic; strict decisions
 # continue to use the V23 champion and the existing gates.
 champion_model=gen
 cp=next(pathlib.Path(sys.argv[9]).rglob("vocab-11503.pt"))
 cpin=hashlib.sha256(cp.read_bytes()).hexdigest()
 cc=torch.load(cp,weights_only=True);assert cc["vocab"]==vocab
 candidate=LM(len(vocab),cc["dim"],cc["context"]);candidate.load_state_dict(cc["state"]);candidate.eval()
 def compare_language(indices):
  global gen
  out=dict(n=len(indices),champion_correct=0,candidate_correct=0,champion_faithful=0,candidate_faithful=0)
  for k in indices:
   d=symbolic(k);symbol=d["value"] if d["value"] is not None and d["confidence"]==1. else pred[k];name=NAMES[k%len(NAMES)]
   for label,model in (("champion",champion_model),("candidate",candidate)):
    gen=model;ans,_=verified_render(name,symbol)
    out[label+"_correct"]+=int(ans==expected(name,truth[k]));out[label+"_faithful"]+=int(ans is not None)
  gen=champion_model
  return out
 r["kronos_v4_first"]=compare_language(sample);r["kronos_v4_second"]=compare_language(fresh)
 assert hashlib.sha256(cp.read_bytes()).hexdigest()==cpin and hashlib.sha256(gpath.read_bytes()).hexdigest()==gpin
 # Independently calibrate the actual end-to-end output, not merely the
 # neural prediction. Use one fixed observation per independent stream.
 def e2e(k):
  d=symbolic(k);p0=pred[k];v=d["value"];use=v is not None and d["confidence"]==1.
  symbol=v if use else p0;name=NAMES[k%len(NAMES)];ans,_=verified_render(name,symbol)
  return dict(confidence=float(variants["verified_only"].flatten()[k]),agreement=bool(use and v==p0),faithful=ans is not None,correct=ans==expected(name,truth[k]),symbol=symbol)
 # Fresh independent calibration stream units, one observation per stream.
 units=[e2e(i*T+T-1) for i in range(n)]
 import math
 def upper(errors,total):
  if not total:return 1.
  # One-sided Wilson upper bound, nominal only (not a formal guarantee).
  p=errors/total;z=1.645;z2=z*z
  return (p+z2/(2*total)+z*math.sqrt(p*(1-p)/total+z2/(4*total*total)))/(1+z2/total)
 def score(rows,th):
  q=[u for u in rows if u["faithful"] and u["agreement"] and u["confidence"]>=th]
  e=sum(not u["correct"] for u in q)
  return dict(n=len(rows),accepted=len(q),errors=e,upper=upper(e,len(q)))
 options=[(score(units[:16],th),th) for th in (.5,.6,.7,.8,.9)]
 eligible=[(m,th) for m,th in options if m["accepted"]>=10 and m["upper"]<=.075]
 chosen=max(eligible,key=lambda q:q[0]["accepted"])[1] if eligible else None
 validation=score(units[16:32],chosen) if chosen is not None else None
 confirmed=bool(validation and validation["accepted"]>=10 and validation["upper"]<=.075)
 held_score=score(units[32:],chosen) if confirmed else None
 # No relaxation of earlier risk and Cognitive Lab gates.
 r["end_to_end_calibration"]=dict(selection=options,threshold=chosen,confirmation=validation,confirmed=confirmed,held=held_score,strict_approved=0)
 # Invoke real Ashgrove navigation module on the predicted symbol, mapped
 # to synthetic tiles. This is a read-only application recommendation.
 app=[dict(symbol=units[i]["symbol"],truth=truth[i*T+T-1]) for i in range(32,n)]
 app_result=subprocess.check_output(["node",str(pathlib.Path(sys.argv[10]).resolve()),str(pathlib.Path(sys.argv[11]).resolve())],input=json.dumps(app),text=True,timeout=15)
 r["ashgrove_runtime"]=json.loads(next(line.removeprefix("KRONOS_APP ") for line in app_result.splitlines() if line.startswith("KRONOS_APP ")))
 r["kronos_language"]=report;r["protocol"]="kronos-v5";r["genesis_sha256"]=gpin
 # V6: frozen, independent one-shot episodes; no shared online feedback.
 # Select on pilot, then test one fixed policy on separate confirmation and held sets.
 def cp_upper(errors,total,alpha=.05):
  if total==0 or errors==total:return 1.
  lo,hi=0.,1.
  for _ in range(48):
   mid=(lo+hi)/2
   tail=sum(math.comb(total,k)*mid**k*(1-mid)**(total-k) for k in range(errors+1))
   if tail>alpha:lo=mid
   else:hi=mid
  return hi
 def independent_episodes(seed,count,corruption=.35):
  global gen
  rr=random.Random(seed);rows=[];xx=torch.zeros(count,9,10);xx[:,:,9]=1
  tt=[];yy=[]
  for k in range(count):
   a,b,d,e=rr.choice(held_matrices);u,v=rr.randrange(3),rr.randrange(3)
   vals=[3*((a*i+b*j+u)%3)+(d*i+e*j+v)%3 for i,j in itertools.product(range(3),repeat=2)]
   obs=rr.sample(range(9),5);target=rr.choice([i for i in range(9) if i not in obs]);bad=rr.random()<corruption
   for z,h in enumerate(obs):
    xx[k,h,9]=0;xx[k,h,(vals[h]+int(bad and z==0))%9]=1
   tt.append(target);yy.append(vals[target])
  logits=c.omega(xx.flatten(1)).reshape(-1,9,9)[torch.arange(count),torch.tensor(tt)]
  probs=logits.softmax(-1)
  for k in range(count):
   p0=int(probs[k].argmax());obs={h:int(xx[k,h,:9].argmax()) for h in range(9) if xx[k,h,9]==0}
   d=search.consensus(tables,obs,tt[k],budget=432,max_errors=1)
   value=d["value"];agree=value is not None and d["confidence"]==1. and value==p0
   name=NAMES[k%len(NAMES)];symbol=value if value is not None and d["confidence"]==1. else p0
   gen=champion_model;answer,_=verified_render(name,symbol)
   gen=candidate;shadow,_=verified_render(name,symbol)
   rows.append(dict(confidence=float(probs[k,p0]),agreement=agree,faithful=answer is not None,correct=answer==expected(name,yy[k]),shadow_correct=shadow==expected(name,yy[k]),shadow_faithful=shadow is not None))
  gen=champion_model
  return rows
 held_matrices=matrices[36:]
 pilot,confirmation,final=[independent_episodes(seed,160) for seed in (606101,606102,606103)]
 def audit(rows,threshold):
  accepted=[u for u in rows if u["agreement"] and u["faithful"] and u["confidence"]>=threshold]
  err=sum(not u["correct"] for u in accepted)
  return dict(n=len(rows),accepted=len(accepted),errors=err,upper=cp_upper(err,len(accepted)),champion_correct=sum(u["correct"] for u in rows),candidate_correct=sum(u["shadow_correct"] for u in rows),champion_faithful=sum(u["faithful"] for u in rows),candidate_faithful=sum(u["shadow_faithful"] for u in rows))
 # Pilot empirical selection only; confirmation has exact one-sided bound for
 # the single fixed rule. Held bound is descriptive, no deployment guarantee.
 options=[(th,audit(pilot,th)) for th in (.15,.25,.35,.45,.55,.65,.75,.85)]
 eligible=[(th,m) for th,m in options if m["accepted"]>=39 and m["errors"]/m["accepted"]<=.05]
 chosen=max(eligible,key=lambda x:x[1]["accepted"])[0] if eligible else None
 confirmation_result=audit(confirmation,chosen) if chosen is not None else None
 confirmed=bool(confirmation_result and confirmation_result["upper"]<=.075)
 final_result=audit(final,chosen) if confirmed else None
 r["v6_independent_calibration"]=dict(pilot=options,threshold=chosen,confirmation=confirmation_result,confirmed=confirmed,held=final_result,held_shadow=audit(final,0.),strict_approved=0,authority=False,scope="fixed frozen one-shot synthetic episodes; not online or real-world calibration; no promotion")
 # V7: freeze V6 policy and audit shifted observation corruption.
 # Fixed threshold .15 was selected in V6; no retuning on the new shift sets.
 shift_results={}
 for label,corruption,seed in (('cleaner',.15,707101),('moderate',.5,707102),('severe',.8,707103)):
  rows_shift=independent_episodes(seed,160,corruption)
  shift_results[label]=audit(rows_shift,.15)
 r["v7_shift_audit"]=dict(threshold=.15,groups=shift_results,strict_approved=0,scope="fresh independent synthetic cases; fixed threshold, no deployment or online guarantee")
 # Real Hestia runtime produces replay-verified trial observations and separate
 # expected outcomes from synthetic fixtures. Eden receives binary event codes,
 # not prose or private memories; the interface does not imply episodic ingestion.
 payload=subprocess.check_output(["node",str(pathlib.Path(__file__).with_name("kronos-hestia-v7.mjs")),sys.argv[12]],text=True,timeout=20)
 hdata=json.loads(payload);codes=torch.tensor(hdata["codes"]);expected_codes=torch.tensor(hdata["expected"])
 count,steps=codes.shape;eh=torch.zeros(count,2,16);decoded_codes=[]
 for j in range(steps):
  value=codes[:,j];a=torch.stack([(value==0).float(),(value==1).float(),(value==2).float(),torch.full((count,),float(j==0)),torch.full((count,),float(j!=0))],1)
  z=c.eden.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),eh.reshape(-1,16)).reshape(-1,2,16)
  eh=torch.where((c.eden.gate(a)>0)[:,:,None],z,eh)
  decoded_codes.append(c.reader(torch.cat((eh.flatten(1),torch.tensor([[0.,1.]]).expand(count,-1)),1)).argmax(1))
 decoded_codes=torch.stack(decoded_codes,1)
 r["v7_hestia_eden"]=dict(episodes=count,events=count*steps,retrieval_correct=int((codes==expected_codes).sum()),eden_correct=int((decoded_codes==expected_codes).sum()),last_correct=int((decoded_codes[:,-1]==expected_codes[:,-1]).sum()),evidence_count=hdata["evidence_count"],future_excluded=hdata["future_excluded"],authorized_actions=0,ingestion=0,scope="binary observation adapter into frozen Eden, not learned language or persistent memory")
 r["protocol"]="kronos-v7"
 print(json.dumps(r),flush=True)
