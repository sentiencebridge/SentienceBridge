// Same four-request budget including independent provenance checks.
// The observed packet history is immutable. A corrected current view is
// rebuilt from acquired packets and verified attestations only.
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {selectLead,assess} from './hybrid-planner-benchmark.mjs';
import {shuffle} from './active-curiosity-fixtures.mjs';
import {trainUncertain} from './uncertain-lineage-benchmark.mjs';
import {uncertainFeatures} from './cognitive-uncertain-lineage.mjs';
import {chooseRelational} from './cognitive-relational-action.mjs';
import {progressSnapshot,observedProgress} from './cognitive-adaptive-threshold.mjs';
import {emptyAttestations,addAttestation,correctedObservation,verificationFeatures,verificationScore} from './cognitive-provenance-attestation.mjs';
import {makeAttestationEvaluation,perturbProvenance,CONDITIONS,TRUSTED_WITNESSES} from './provenance-attestation-evaluation.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const copy=structuredClone;
const MODES=['no-check','fixed-check','risk-check','risk-no-repair'];
function rebuild(claim,initial,initialEvents,history,ledger){
 const transform=observations=>observations.map(m=>correctedObservation(m,ledger));
 let r=runTemporalCycle(emptyTemporalCycle(),{claim:copy(claim),observations:transform(initial),events:copy(initialEvents)});
 for(const packet of history)r=runTemporalCycle(r.state,{claim:copy(claim),observations:transform(packet.observations),events:copy(packet.events)});
 return r;
}
export function runAttestation(ep,mode,{models,seed=1}={}){
 if(!MODES.includes(mode)||!models.uncertain.frozen)throw Error('Invalid frozen policy');
 let remaining=shuffle(ep.options,seed).map(o=>copy(o.descriptor)),ledger=emptyAttestations(),history=[],used=0,checked=0,stagnation=0;
 let {state,report}=rebuild(ep.claim,ep.initial,ep.initialEvents,history,ledger);
 const records=[{request:0,selection:null,...assess(report,ep.target,ep.truth)}];
 for(let request=1;request<=4;request++){
  const ordinary=remaining.filter(d=>d.kind!=='verification');
  const baseId=selectLead('active',ordinary,state,report);
  const features=uncertainFeatures(ordinary,state,report,5-request,stagnation);
  const decision=chooseRelational(models.uncertain,features,baseId,used);
  const checks=remaining.filter(d=>d.kind==='verification').map(d=>({d,f:verificationFeatures(d,state,report,ledger,5-request)})).filter(x=>x.f.acquired&&!x.f.checked);
  const ranked=checks.map(x=>({...x,score:verificationScore(x.f)})).sort((a,b)=>b.score-a.score);
  let check=null;
  if(!checked&&mode==='fixed-check'&&request===3)check=checks[0]||null;
  if(!checked&&['risk-check','risk-no-repair'].includes(mode)&&request>=2&&ranked[0]?.score>=3)check=ranked[0];
  const id=check?check.d.id:decision.id;
  const selection=remaining.splice(remaining.findIndex(d=>d.id===id),1)[0];
  const acquired=ep.options.find(o=>o.descriptor.id===id);
  const before=progressSnapshot(state,report);
  let attestation=null;
  if(check){
   checked++;
   ledger=addAttestation(ledger,copy(acquired.attestation),{trustedWitnesses:TRUSTED_WITNESSES});
   attestation=ledger.records.at(-1);
   history.push({observations:[],events:[]});
  }else{
   used+=Number(decision.changed);
   history.push(copy(acquired.payload));
  }
  // All past raw packets remain unchanged; correction affects the current derived view.
  ({state,report}=rebuild(ep.claim,ep.initial,ep.initialEvents,history,mode==='risk-no-repair'?emptyAttestations():ledger));
  stagnation=observedProgress(before,progressSnapshot(state,report)).informative?0:stagnation+1;
  records.push({request,selection,decision:check?null:decision,checkFeatures:check?.f??null,attestation,...assess(report,ep.target,ep.truth)});
 }
 const f=records.at(-1);
 return {episode:ep.id,family:ep.family,seed,policy:mode,budget:4,records,ledger,rawHistory:history,finalCorrect:f.correct,finalFalse:f.falseCommitment,finalUnsupported:f.unsupportedCommitment,checks:checked,overrides:used};
}
export function evaluateAttestations(models,episodes=makeAttestationEvaluation()){
 const hash=modelHash(models),rows=[];
 for(const [i,original] of episodes.entries())for(const seed0 of [11801,13217,17103])for(const condition of CONDITIONS){
  const seed=seed0+i*101,e=perturbProvenance(original,condition);
  const actual=new Map([...original.initial,...original.options.flatMap(o=>o.payload?.observations||[])].map(m=>[m.id,m.origin||m.source]));
  for(const mode of MODES){
   const r=runAttestation(e,mode,{models,seed});
   const verified=r.ledger.records.filter(x=>x.status==='verified');
   const acquiredForged=condition!=='clean'&&r.rawHistory.some(p=>p.observations.some(m=>m.id===original.forgedId));
   rows.push({...r,condition,acquiredForged:Number(acquiredForged),verified:verified.length,
    corrected:mode!=='risk-no-repair'?verified.filter(x=>condition!=='clean'&&x.reportId===original.forgedId&&x.origin===actual.get(x.reportId)).length:0,
    falseVerified:verified.filter(x=>x.origin!==actual.get(x.reportId)).length,disputed:r.ledger.records.filter(x=>x.status==='disputed').length});
  }
 }
 if(modelHash(models)!==hash)throw Error('Evaluation mutated model');
 const aggregate=rs=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.policy===mode),n=r.length,sum=k=>r.reduce((s,x)=>s+x[k],0);
  return [mode,{correct:r.filter(x=>x.finalCorrect).length,total:n,accuracy:r.filter(x=>x.finalCorrect).length/n,
  falseCommitments:r.filter(x=>x.finalFalse).length,unsupportedCommitments:r.filter(x=>x.finalUnsupported).length,
  checks:sum('checks'),overrides:sum('overrides'),acquiredForged:sum('acquiredForged'),verified:sum('verified'),corrected:sum('corrected'),falseVerified:sum('falseVerified'),disputed:sum('disputed')}];
 }));
 const paired={};
 for(const condition of CONDITIONS){
  const r=rows.filter(x=>x.condition===condition);
  paired[condition]=Object.fromEntries(MODES.filter(x=>x!=='risk-check').map(mode=>{
   const ds=r.filter(x=>x.policy==='risk-check').map(x=>Number(x.finalCorrect)-Number(r.find(y=>y.policy===mode&&y.episode===x.episode&&y.seed===x.seed).finalCorrect));
   return [mode,{improved:ds.filter(x=>x===1).length,regressed:ds.filter(x=>x===-1).length}];
  }));
 }
 return {protocol:'independent-provenance-attestation-v1',synthetic:true,modelHash:hash,evaluationEpisodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),
 byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(x=>x.condition===c))])),paired,rows,
 caveat:'Trusted witness IDs are supplied by simulator, not cryptographically authenticated. Two agreeing designated witnesses permit a correction; disagreement leaves raw identity unchanged. Only report origins are forged. Current view is rebuilt, prior externally recorded decisions remain unchanged. Risk score is hand designed; no new learning or evaluation tuning.'};
}
export {trainUncertain};
