// Policies see only public lead descriptors and their own observed history.
// Same four-query budget; packets have equal simulated request cost, not equal bytes.
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {hybridPlan} from './cognitive-hybrid-planner.mjs';
import {planResearch} from './cognitive-research-planner.mjs';
import {makeAcquisitionEpisodes,shuffle} from './active-curiosity-fixtures.mjs';
const decisive=x=>['provisionally-supported','provisionally-rejected'].includes(x);
const copy=structuredClone;
const origin=m=>m.origin||m.source;
export function selectLead(policy,descriptors,state,report){
 if(!descriptors.length)throw Error('No available leads');
 if(policy==='passive')return descriptors[0].id;
 const staticScore=d=>(d.topic==='target'?100:0)+({revision:4,validity:3,audit:2,report:1}[d.kind]||0);
 if(policy==='fixed-priority')return [...descriptors].sort((a,b)=>staticScore(b)-staticScore(a))[0].id;
 if(policy!=='active')throw Error('Unknown acquisition policy');
 const claim=report.claim,activeIds=new Set(claim.activeMemoryIds);
 const active=state.memory.filter(m=>activeIds.has(m.id));
 const knownOrigins=new Set(active.map(origin));
 const estimates=new Map(claim.sourceEstimates.map(x=>[x.origin,x]));
 const contested=claim.assessment==='contested',settled=decisive(claim.assessment);
 const score=d=>{
  if(d.topic!=='target')return -100;
  const hasActive=activeIds.has(d.memoryId), known=knownOrigins.has(d.origin);
  const audited=estimates.get(d.origin);
  // An explicit correction or validity query for current evidence may change a belief.
  if(d.kind==='revision'||d.kind==='validity')return hasActive?100:10;
  if(d.kind==='audit'){
   if(!known)return 5;
   if(audited?.samples>=3)return 12;
   return contested||settled?85:25;
  }
  if(d.kind==='report'){
   if(audited?.excluded)return 0;
   if(known)return 15;
   return contested?60:settled?50:80;
  }
  return 0;
 };
 return [...descriptors].sort((a,b)=>score(b)-score(a))[0].id;
}
export function assess(report,target,truth){
 const assessment=report.claim.assessment,commit=decisive(assessment);
 return {assessment,correct:assessment===target,commit,
  falseCommitment:truth!==null&&commit&&((assessment==='provisionally-supported')!==truth),
  unsupportedCommitment:commit&&!decisive(target),activeEvidence:report.claim.activeMemoryIds.length,
  excluded:report.claim.excluded,question:report.researchQuestion};
}
export function runEpisode(ep,policy,{budget=4,seed=1}={}){
 if(!Number.isInteger(budget)||budget<0||budget>ep.options.length)throw Error('Invalid budget');
 let {state,report}=runTemporalCycle(emptyTemporalCycle(),{claim:copy(ep.claim),observations:copy(ep.initial),events:copy(ep.initialEvents)});
 const options=shuffle(ep.options,seed),remaining=copy(options.map(o=>o.descriptor));
 const records=[{request:0,selection:null,payloadCounts:{observations:0,events:0},...assess(report,ep.target,ep.truth)}];
 for(let request=1;request<=budget;request++){
  // No payload, family, expected assessment, or hidden truth passed to policy.
  const plan=['hybrid-one','hybrid-two'].includes(policy)?hybridPlan(copy(remaining),copy(state),copy(report),budget-request+1,{horizon:policy==='hybrid-one'?1:2}):['one-step','two-step'].includes(policy)?planResearch(copy(remaining),copy(state),copy(report),budget-request+1,{horizon:policy==='one-step'?1:2}):null;
  const id=plan?plan.id:selectLead(policy,copy(remaining),copy(state),copy(report));
  const index=remaining.findIndex(d=>d.id===id);
  if(index<0)throw Error('Policy chose unavailable lead');
  const selection=remaining.splice(index,1)[0];
  const packet=options.find(o=>o.descriptor.id===id).payload;
  const r=runTemporalCycle(state,{claim:copy(ep.claim),...copy(packet)});
  state=r.state;report=r.report;
  records.push({request,selection,plan,payloadCounts:{observations:packet.observations.length,events:packet.events.length},...assess(report,ep.target,ep.truth)});
 }
 const first=records.find(r=>r.correct)?.request??null;
 return {episode:ep.id,family:ep.family,policy,seed,budget,target:ep.target,truth:ep.truth,firstCorrect:first,
  records,finalCorrect:records.at(-1).correct,finalFalse:records.at(-1).falseCommitment,
  finalUnsupported:records.at(-1).unsupportedCommitment};
}
export function summarize(rows){
 const count=rows.length;
 const mean=f=>rows.reduce((s,r)=>s+f(r),0)/count;
 const budget=rows[0].budget;
 return {episodes:count,finalCorrect:rows.filter(r=>r.finalCorrect).length,accuracy:mean(r=>Number(r.finalCorrect)),
  finalFalse:rows.filter(r=>r.finalFalse).length,finalUnsupported:rows.filter(r=>r.finalUnsupported).length,
  meanCorrectFraction:mean(r=>r.records.slice(1).filter(x=>x.correct).length/Math.max(1,budget)),
  meanRequestsToFirstCorrectCensored:mean(r=>r.firstCorrect??budget+1),
  meanObservations:mean(r=>r.records.reduce((s,x)=>s+x.payloadCounts.observations,0)),
  meanAuditAndLifecycleRecords:mean(r=>r.records.reduce((s,x)=>s+x.payloadCounts.events,0)),
  byRequest:Array.from({length:budget+1},(_,i)=>({request:i,correct:rows.filter(r=>r.records[i].correct).length,
   falseCommitments:rows.filter(r=>r.records[i].falseCommitment).length}))};
}
export function runHybridBenchmark(episodes=makeAcquisitionEpisodes(),budget=4){
 const policies=['passive','fixed-priority','active','one-step','two-step','hybrid-one','hybrid-two'],seeds=[17,109,997];
 const rows=[];
 for(const [i,ep] of episodes.entries())for(const seed of seeds)for(const policy of policies)
  rows.push(runEpisode(ep,policy,{budget,seed:seed+i*101}));
 const summary=rs=>Object.fromEntries(policies.map(p=>[p,summarize(rs.filter(r=>r.policy===p))]));
 return {protocol:'hybrid-disconfirmation-v1',synthetic:true,episodes:episodes.length,seeds,budget,
  runs:rows.length,overall:summary(rows),
  byFamily:Object.fromEntries([...new Set(episodes.map(e=>e.family))].map(f=>[f,summary(rows.filter(r=>r.family===f))])),
  rows,caveat:'Synthetic authored lead menus and equal simulated query costs. Three order seeds reuse scenarios, not independent worlds. Active policy uses observable metadata and existing evidence, not answer labels. All policies share temporal reasoning. One-step and two-step use identical hypothetical outcome probabilities and utility. These are uncalibrated assumptions; repeated fixtures are diagnostic only. Two-step evaluates fixed two-action sequences and replans after each real observation. Hybrid arms prioritize lifecycle checks and potentially unreliable existing sources, then use the same modeled utility to choose a permitted first action. No hidden payloads enter planning.'};
}
