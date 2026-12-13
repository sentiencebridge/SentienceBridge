// Matched dispute-aware planning; original four-request budget.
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
import {makeDisputePlanningEvaluation} from './dispute-planning-evaluation.mjs';
import {assessProvenance} from './cognitive-provenance-conditional.mjs';
import {finalView} from './provenance-conditional-benchmark.mjs';
import {trainVerification} from './verification-value-benchmark.mjs';
import {checkFeatures,emptyCheckModel,observeCheck,freezeCheck,chooseCheck} from './cognitive-verification-value.mjs';
import {utility} from './cognitive-switch-value.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const copy=structuredClone;
const MODES=['raw-planning','withhold-planning','conditional-planning'];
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
function step(ep,s,models,checkId=null,checkDecision=null,{mode='raw-planning',forcedId=null}={}){
 const left=5-s.records.length;
 if(left<1||checkId&&(s.checked||!candidates(s).some(c=>c.id===checkId)))throw Error('Invalid acquisition');
 const ordinary=s.remaining.filter(d=>d.kind!=='verification');
 const dispute=s.ledger.records.find(r=>r.status==='disputed');
 let planning={state:s.state,report:s.report},view=null,restricted=false;
 if(dispute&&mode!=='raw-planning'){
  view=assessProvenance({claim:ep.claim,initial:ep.initial,initialEvents:ep.initialEvents,history:s.history,ledger:s.ledger,trustedWitnesses:TRUSTED_WITNESSES},{mode:'consensus'});
  const ids=new Set(s.ledger.records.filter(r=>r.status==='disputed').map(r=>r.reportId));
  const lifecycle=[{events:ep.initialEvents},...s.history].some(p=>p.events.some(e=>['expiry','supersession'].includes(e.kind)&&[e.memoryId,e.oldId,e.newId].some(id=>ids.has(id))));
  if(!lifecycle&&(mode==='withhold-planning'||view.abstained)){
   const filter=ms=>ms.filter(m=>!ids.has(m.id));
   planning=rebuild({...ep,initial:filter(ep.initial)},s.history.map(p=>({...p,observations:filter(p.observations)})),s.ledger);restricted=true;
  }
 }
 const baseId=selectLead('active',ordinary,planning.state,planning.report);
 const f=uncertainFeatures(ordinary,planning.state,planning.report,left,s.stagnation),decision=chooseRelational(models.uncertain,f,baseId,s.used);
 if(forcedId&&(!dispute||checkId||!ordinary.some(d=>d.id===forcedId)))throw Error('Invalid oracle action');
 const id=checkId||forcedId||decision.id,selection=s.remaining.find(d=>d.id===id);
 const acquired=ep.options.find(o=>o.descriptor.id===id);
 let ledger=s.ledger,attestation=null,packet;
 if(checkId){
  ledger=addAttestation(ledger,copy(acquired.attestation),{trustedWitnesses:TRUSTED_WITNESSES});
  attestation=ledger.records.at(-1);packet={observations:[],events:[]};
 }else packet=copy(acquired.payload);
 const history=[...s.history,packet],r=rebuild(ep,history,ledger);
 return {...r,remaining:s.remaining.filter(d=>d.id!==id),ledger,history,used:s.used+Number(!checkId&&!forcedId&&decision.changed),
  checked:s.checked+Number(!!checkId),stagnation:observedProgress(progressSnapshot(s.state,s.report),progressSnapshot(r.state,r.report)).informative?0:s.stagnation+1,
  records:[...s.records,{request:s.records.length,selection,decision:checkId?null:decision,checkDecision,attestation,planning:{restricted,assessment:planning.report.claim.assessment,conditional:view?.reason??null,forced:!!forcedId},...assess(r.report,ep.target,ep.truth)}]};
}

function finish(ep,s,mode){
 const f=s.records.at(-1),run={episode:ep.id,family:ep.family,policy:mode,budget:4,records:s.records,ledger:s.ledger,rawHistory:s.history,checks:s.checked,overrides:s.used,finalCorrect:f.correct,finalFalse:f.falseCommitment,finalUnsupported:f.unsupportedCommitment};
 return {...finalView(ep,run,'withhold'),policy:mode};
}
export function runDisputePlanning(ep,mode,{models,seed=1}={}){
 if(!MODES.includes(mode))throw Error('Unknown mode');
 let s=initial(ep,seed);
 while(s.records.length<5){
  const check=!s.checked&&s.records.length>=2?chooseCheck(models.verification,candidates(s)):null;
  s=step(ep,s,models,check?.id??null,check,{mode});
 }
 return {...finish(ep,s,mode),seed};
}
export function disputeOracle(ep,models,seed){
 let s=initial(ep,seed),alternatives=[];
 while(s.records.length<5){
  if(s.ledger.records.some(r=>r.status==='disputed')){
   for(const d of s.remaining.filter(d=>d.kind!=='verification')){
    let n=step(ep,s,models,null,null,{forcedId:d.id});
    while(n.records.length<5)n=step(ep,n,models);
    const final=finish(ep,n,'oracle');
    alternatives.push({request:s.records.length,id:d.id,correct:final.finalCorrect,unsupported:final.finalUnsupported,false:final.finalFalse});
   }
  }
  const check=!s.checked&&s.records.length>=2?chooseCheck(models.verification,candidates(s)):null;
  s=step(ep,s,models,check?.id??null,check);
 }
 const base=finish(ep,s,'raw-planning');
 return {baseCorrect:base.finalCorrect,anyCorrect:base.finalCorrect||alternatives.some(x=>x.correct),opportunities:alternatives.length,alternatives};
}
export function evaluateDisputePlanning(models,episodes=makeDisputePlanningEvaluation()){
 if(!models.uncertain.frozen||!models.verification.frozen)throw Error('Frozen models required');
 const hash=modelHash(models),rows=[],oracle=[];
 for(const [i,original] of episodes.entries())for(const seed0 of [14801,16217,20103])for(const condition of CONDITIONS){
  const seed=seed0+i*101,ep=perturbProvenance(original,condition);
  for(const mode of MODES)rows.push({...runDisputePlanning(ep,mode,{models,seed}),condition});
  oracle.push({episode:ep.id,seed,condition,...disputeOracle(ep,models,seed)});
 }
 if(hash!==modelHash(models))throw Error('Evaluation mutated model');
 const aggregate=rs=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.policy===mode);
  return [mode,{correct:r.filter(x=>x.finalCorrect).length,total:r.length,accuracy:r.filter(x=>x.finalCorrect).length/r.length,
  falseCommitments:r.filter(x=>x.finalFalse).length,unsupportedCommitments:r.filter(x=>x.finalUnsupported).length,
  disputes:r.filter(x=>x.ledger.records.some(a=>a.status==='disputed')).length,
  restrictedSteps:r.flatMap(x=>x.records).filter(x=>x.planning?.restricted).length,
  checks:r.reduce((s,x)=>s+x.checks,0),overrides:r.reduce((s,x)=>s+x.overrides,0)}];
 }));
 const paired={};
 for(const condition of CONDITIONS){
  const rs=rows.filter(x=>x.condition===condition);
  paired[condition]=Object.fromEntries(MODES.slice(1).map(mode=>{
   const pairs=rs.filter(x=>x.policy===mode).map(x=>[x,rs.find(y=>y.policy==='raw-planning'&&x.episode===y.episode&&x.seed===y.seed)]);
   return [mode,{improved:pairs.filter(([x,y])=>x.finalCorrect&&!y.finalCorrect).length,regressed:pairs.filter(([x,y])=>!x.finalCorrect&&y.finalCorrect).length,
   changedTrajectories:pairs.filter(([x,y])=>JSON.stringify(x.records.map(r=>r.selection?.id))!==JSON.stringify(y.records.map(r=>r.selection?.id))).length}];
  }));
 }
 return {protocol:'dispute-aware-planning-v1',synthetic:true,modelHash:hash,evaluationEpisodes:episodes.length,evalRuns:rows.length,
 overall:aggregate(rows),byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),paired,
 oracleByCondition:Object.fromEntries(CONDITIONS.map(c=>{const o=oracle.filter(x=>x.condition===c);return [c,{runs:o.length,baseCorrect:o.filter(x=>x.baseCorrect).length,anyCorrect:o.filter(x=>x.anyCorrect).length,withOpportunity:o.filter(x=>x.opportunities>0).length}]})),rows,oracle,
 caveat:'Same four requests, one verification and frozen learners. All final assessments withhold disputed reports. Raw records retained; restricted view affects only ordinary lead selection after an observed dispute. Oracle forces one ordinary action then resumes raw planning; it is not an admissible online policy. Synthetic identities and audits, no real-world verification.'};
}
export {trainUncertain,trainVerification};
