// Paired verification opportunity learning with the original four-request budget.
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {selectLead,assess} from './hybrid-planner-benchmark.mjs';
import {shuffle} from './active-curiosity-fixtures.mjs';
import {trainUncertain} from './uncertain-lineage-benchmark.mjs';
import {uncertainFeatures} from './cognitive-uncertain-lineage.mjs';
import {chooseRelational} from './cognitive-relational-action.mjs';
import {progressSnapshot,observedProgress} from './cognitive-adaptive-threshold.mjs';
import {emptyAttestations,addAttestation,correctedObservation,verificationFeatures} from './cognitive-provenance-attestation.mjs';
import {makeAttestationEvaluation,perturbProvenance,CONDITIONS,TRUSTED_WITNESSES} from './provenance-attestation-evaluation.mjs';
import {runAttestation} from './provenance-attestation-benchmark.mjs';
import {makeVerificationEvaluation} from './verification-value-evaluation.mjs';
import {checkFeatures,emptyCheckModel,observeCheck,freezeCheck,chooseCheck} from './cognitive-verification-value.mjs';
import {utility} from './cognitive-switch-value.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const copy=structuredClone;
const MODES=['no-check','fixed-check','risk-check','risk-no-repair','pooled-value','contextual-value'];
function rebuild(ep,history,ledger){
 const transform=observations=>observations.map(m=>correctedObservation(m,ledger));
 let r=runTemporalCycle(emptyTemporalCycle(),{claim:copy(ep.claim),observations:transform(ep.initial),events:copy(ep.initialEvents)});
 for(const p of history)r=runTemporalCycle(r.state,{claim:copy(ep.claim),observations:transform(p.observations),events:copy(p.events)});
 return r;
}
function initial(ep,seed){
 const ledger=emptyAttestations(),history=[],r=rebuild(ep,history,ledger);
 return {...r,remaining:shuffle(ep.options,seed).map(o=>copy(o.descriptor)),ledger,history,used:0,checked:0,stagnation:0,records:[{request:0,selection:null,...assess(r.report,ep.target,ep.truth)}]};
}
function candidates(s){
 return s.remaining.filter(d=>d.kind==='verification').map(d=>({id:d.id,features:checkFeatures(verificationFeatures(d,s.state,s.report,s.ledger,5-s.records.length),d,s.state,s.report)})).filter(c=>c.features.acquired&&!c.features.checked);
}
function step(ep,s,models,checkId=null,checkDecision=null){
 const left=5-s.records.length;
 if(left<1||checkId&&(s.checked||!candidates(s).some(c=>c.id===checkId)))throw Error('Invalid acquisition');
 const ordinary=s.remaining.filter(d=>d.kind!=='verification'),baseId=selectLead('active',ordinary,s.state,s.report);
 const f=uncertainFeatures(ordinary,s.state,s.report,left,s.stagnation),decision=chooseRelational(models.uncertain,f,baseId,s.used);
 const id=checkId||decision.id,selection=s.remaining.find(d=>d.id===id);
 const acquired=ep.options.find(o=>o.descriptor.id===id);
 let ledger=s.ledger,attestation=null,packet;
 if(checkId){
  ledger=addAttestation(ledger,copy(acquired.attestation),{trustedWitnesses:TRUSTED_WITNESSES});
  attestation=ledger.records.at(-1);packet={observations:[],events:[]};
 }else packet=copy(acquired.payload);
 const history=[...s.history,packet],r=rebuild(ep,history,ledger);
 return {...r,remaining:s.remaining.filter(d=>d.id!==id),ledger,history,used:s.used+Number(!checkId&&decision.changed),
  checked:s.checked+Number(!!checkId),stagnation:observedProgress(progressSnapshot(s.state,s.report),progressSnapshot(r.state,r.report)).informative?0:s.stagnation+1,
  records:[...s.records,{request:s.records.length,selection,decision:checkId?null:decision,checkDecision,attestation,...assess(r.report,ep.target,ep.truth)}]};
}
const reward=s=>{const f=s.records.at(-1);return utility({correct:f.correct,falseCommitment:f.falseCommitment,unsupportedCommitment:f.unsupportedCommitment})-.08*s.used;};
function suffix(ep,s,models,checkId=null){
 let n=step(ep,s,models,checkId);
 while(n.records.length<5)n=step(ep,n,models);
 return {reward:reward(n),correct:n.records.at(-1).correct,actions:n.records.slice(s.records.length).map(r=>r.selection.id)};
}
export function trainVerification(models,episodes=makeAttestationEvaluation()){
 const model=emptyCheckModel(),traces=[];
 for(const [i,original] of episodes.entries())for(const seed0 of [5119,7129,9139])for(const condition of CONDITIONS){
  const seed=seed0+i*113,ep=perturbProvenance(original,condition);
  let s=initial(ep,seed);
  while(s.records.length<5){
   if(s.records.length>=2){
    const options=candidates(s);
    if(options.length){
     const base=suffix(ep,s,models);
     for(const c of options){
      const alt=suffix(ep,s,models,c.id),id='train_'+i+'_'+seed0+'_'+condition+'_'+s.records.length+'_'+c.id;
      observeCheck(model,{id,features:c.features,delta:alt.reward-base.reward,grader:'synthetic:external_fixture_grader'});
      traces.push({id,episode:original.id,seed,condition,prefix:s.records.slice(1).map(r=>r.selection.id),candidate:c.id,base,alternative:alt});
     }
    }
   }
   s=step(ep,s,models);
  }
 }
 return {model:freezeCheck(model),traces};
}
export function runVerification(ep,mode,{models,seed=1}={}){
 if(!MODES.includes(mode))throw Error('Unknown policy');
 if(!['pooled-value','contextual-value'].includes(mode))return runAttestation(ep,mode,{models,seed});
 let s=initial(ep,seed);
 while(s.records.length<5){
  const decision=!s.checked&&s.records.length>=2?chooseCheck(models.verification,candidates(s),{pooled:mode==='pooled-value'}):null;
  s=step(ep,s,models,decision?.id??null,decision);
 }
 const f=s.records.at(-1);
 return {episode:ep.id,family:ep.family,seed,policy:mode,budget:4,records:s.records,ledger:s.ledger,rawHistory:s.history,
 finalCorrect:f.correct,finalFalse:f.falseCommitment,finalUnsupported:f.unsupportedCommitment,checks:s.checked,overrides:s.used};
}
export function verificationOracle(ep,models,seed){
 let s=initial(ep,seed),best=null;
 const baseline=suffix(ep,s,models);let anyCorrect=baseline.correct;
 while(s.records.length<5){
  if(s.records.length>=2)for(const c of candidates(s)){
   const alt=suffix(ep,s,models,c.id);anyCorrect||=alt.correct;
   if(!best||alt.reward>best.reward)best={...alt,id:c.id,request:s.records.length};
  }
  s=step(ep,s,models);
 }
 return {baseCorrect:baseline.correct,anyCorrect,bestGain:Math.max(0,(best?.reward??baseline.reward)-baseline.reward)};
}
export function evaluateVerification(models,episodes=makeVerificationEvaluation()){
 if(!models.uncertain.frozen||!models.verification.frozen)throw Error('Frozen models required');
 const hash=modelHash(models),rows=[],oracle=[];
 for(const [i,original] of episodes.entries())for(const seed0 of [12801,14217,18103])for(const condition of CONDITIONS){
  const seed=seed0+i*101,e=perturbProvenance(original,condition);
  const actual=new Map([...original.initial,...original.options.flatMap(o=>o.payload?.observations||[])].map(m=>[m.id,m.origin||m.source]));
  for(const mode of MODES){
   const r=runVerification(e,mode,{models,seed}),v=r.ledger.records.filter(x=>x.status==='verified');
   rows.push({...r,condition,acquiredForged:Number(condition!=='clean'&&r.rawHistory.some(p=>p.observations.some(m=>m.id===original.forgedId))),
    corrected:mode!=='risk-no-repair'?v.filter(x=>condition!=='clean'&&x.reportId===original.forgedId&&x.origin===actual.get(x.reportId)).length:0,
    falseVerified:v.filter(x=>x.origin!==actual.get(x.reportId)).length,disputed:r.ledger.records.filter(x=>x.status==='disputed').length});
  }
  oracle.push({episode:original.id,seed,condition,...verificationOracle(e,models,seed)});
 }
 if(modelHash(models)!==hash)throw Error('Evaluation mutated models');
 const aggregate=rs=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.policy===mode),sum=k=>r.reduce((s,x)=>s+x[k],0);
  return [mode,{correct:r.filter(x=>x.finalCorrect).length,total:r.length,accuracy:r.filter(x=>x.finalCorrect).length/r.length,
  falseCommitments:r.filter(x=>x.finalFalse).length,unsupportedCommitments:r.filter(x=>x.finalUnsupported).length,
  checks:sum('checks'),overrides:sum('overrides'),acquiredForged:sum('acquiredForged'),corrected:sum('corrected'),falseVerified:sum('falseVerified'),disputed:sum('disputed'),
  netReward:r.reduce((s,x)=>s+utility({correct:x.finalCorrect,falseCommitment:x.finalFalse,unsupportedCommitment:x.finalUnsupported})-.08*x.overrides,0)/r.length}];
 }));
 const paired={};
 for(const condition of CONDITIONS){
  const r=rows.filter(x=>x.condition===condition);
  paired[condition]=Object.fromEntries(MODES.filter(x=>x!=='contextual-value').map(mode=>{
   const ds=r.filter(x=>x.policy==='contextual-value').map(x=>Number(x.finalCorrect)-Number(r.find(y=>y.policy===mode&&y.episode===x.episode&&y.seed===x.seed).finalCorrect));
   return [mode,{improved:ds.filter(x=>x===1).length,regressed:ds.filter(x=>x===-1).length}];
  }));
 }
 return {protocol:'learned-verification-value-v1',synthetic:true,modelHash:hash,trainingGrades:models.verification.grades.length,evaluationEpisodes:episodes.length,evalRuns:rows.length,
 overall:aggregate(rows),byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(x=>x.condition===c))])),paired,
 oracleByCondition:Object.fromEntries(CONDITIONS.map(c=>{const o=oracle.filter(x=>x.condition===c);return [c,{runs:o.length,baseCorrect:o.filter(x=>x.baseCorrect).length,anyCorrect:o.filter(x=>x.anyCorrect).length}]})),
 rows,oracle,caveat:'Trusted synthetic witness identities, same query budget, one verification only. Original attestation scenarios now train the verification selector. Oracle is offline only. No real-world authentication.'};
}
export {trainUncertain};
