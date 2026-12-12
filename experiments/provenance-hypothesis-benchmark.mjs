// Matched dispute-aware planning; original four-request budget.
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {selectLead,assess} from './hybrid-planner-benchmark.mjs';
import {shuffle} from './active-curiosity-fixtures.mjs';
import {trainUncertain} from './uncertain-lineage-benchmark.mjs';
import {uncertainFeatures} from './cognitive-uncertain-lineage.mjs';
import {chooseRelational} from './cognitive-relational-action.mjs';
import {progressSnapshot,observedProgress} from './cognitive-adaptive-threshold.mjs';
import {emptyAttestations,addAttestation,correctedObservation,verificationFeatures} from './cognitive-provenance-attestation.mjs';
import {TRUSTED_WITNESSES} from './provenance-attestation-evaluation.mjs';
import {makeHypothesisEvaluation,perturbHypothesis,CONDITIONS} from './provenance-hypothesis-evaluation.mjs';
import {hypothesizeIdentity,hypothesisView} from './cognitive-provenance-hypothesis.mjs';
import {resolveIndependentDispute} from './cognitive-provenance-dependency.mjs';
import {resolveDispute,REGISTRIES} from './cognitive-provenance-quorum.mjs';
import {runAttestation} from './provenance-attestation-benchmark.mjs';
import {makeDisputePlanningEvaluation} from './dispute-planning-evaluation.mjs';
import {assessProvenance} from './cognitive-provenance-conditional.mjs';
import {finalView} from './provenance-conditional-benchmark.mjs';
import {trainVerification} from './verification-value-benchmark.mjs';
import {checkFeatures,emptyCheckModel,observeCheck,freezeCheck,chooseCheck} from './cognitive-verification-value.mjs';
import {utility} from './cognitive-switch-value.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const copy=structuredClone;
const MODES=['conditional-control','dependency-resolve','hypothesis-withhold','hypothesis-plan'];
function rebuild(ep,history,ledger){
 const transform=observations=>observations.map(m=>correctedObservation(m,ledger));
 let r=runTemporalCycle(emptyTemporalCycle(),{claim:copy(ep.claim),observations:transform(ep.initial),events:copy(ep.initialEvents)});
 for(const p of history)r=runTemporalCycle(r.state,{claim:copy(ep.claim),observations:transform(p.observations),events:copy(p.events)});
 return r;
}
function initial(ep,seed){
 const ledger=emptyAttestations(),history=[],r=rebuild(ep,history,ledger);
 return {...r,remaining:shuffle(ep.options,seed).map(o=>copy(o.descriptor)),ledger,history,used:0,checked:0,resolved:0,stagnation:0,records:[{request:0,selection:null,...assess(r.report,ep.target,ep.truth)}]};
}
function candidates(s){
 return s.remaining.filter(d=>d.kind==='verification').map(d=>({id:d.id,features:checkFeatures(verificationFeatures(d,s.state,s.report,s.ledger,5-s.records.length),d,s.state,s.report)})).filter(c=>c.features.acquired&&!c.features.checked);
}
function step(ep,s,models,checkId=null,checkDecision=null,{mode='conditional-control'}={}){
 const left=5-s.records.length;
 if(left<1||checkId&&(s.checked||!candidates(s).some(c=>c.id===checkId)))throw Error('Invalid acquisition');
 const ordinary=s.remaining.filter(d=>!['verification','resolution'].includes(d.kind));
 const dispute=s.ledger.records.find(r=>r.status==='disputed');
 let planning={state:s.state,report:s.report},view=null,restricted=false;
 if(dispute){
  view=assessProvenance({claim:ep.claim,initial:ep.initial,initialEvents:ep.initialEvents,history:s.history,ledger:s.ledger,trustedWitnesses:REGISTRIES},{mode:'consensus'});
  const ids=new Set(s.ledger.records.filter(r=>r.status==='disputed').map(r=>r.reportId));
  const lifecycle=[{events:ep.initialEvents},...s.history].some(p=>p.events.some(e=>['expiry','supersession'].includes(e.kind)&&[e.memoryId,e.oldId,e.newId].some(id=>ids.has(id))));
  if(!lifecycle&&view.abstained){
   const filter=ms=>ms.filter(m=>!ids.has(m.id));
   planning=rebuild({...ep,initial:filter(ep.initial)},s.history.map(p=>({...p,observations:filter(p.observations)})),s.ledger);restricted=true;
  }
 }
 // A proposed identity may nominate a research action, but only a
 // discriminating action supported by observable menu metadata is eligible.
 let proposal=null,proposalPlanning=false;
 if(mode==='hypothesis-plan'&&dispute?.resolution?.status==='hypothesis'){
  proposal=dispute.resolution.proposedQuorum;
  const hypothetical=rebuild(ep,s.history,hypothesisView(s.ledger));
  const alternative=selectLead('active',ordinary,hypothetical.state,hypothetical.report);
  const d=ordinary.find(x=>x.id===alternative);
  // Auditing the proposed source can assess its reliability, not its identity.
  // Do not use hypothetical identity for a final assessment.
  if(d?.kind==='audit'&&d.topic==='target'&&d.origin===proposal){
   planning=hypothetical;proposalPlanning=true;
  }
 }
 const baseId=selectLead('active',ordinary,planning.state,planning.report);
 const f=uncertainFeatures(ordinary,planning.state,planning.report,left,s.stagnation),decision=chooseRelational(models.uncertain,f,baseId,s.used);
 const resolution=!s.resolved&&dispute&&mode!=='conditional-control'&&(mode==='always-resolve'||view?.abstained)
  ?s.remaining.find(d=>d.kind==='resolution'&&d.reportId===dispute.reportId):null;
 const id=resolution?.id||checkId||decision.id,selection=s.remaining.find(d=>d.id===id);
 const acquired=ep.options.find(o=>o.descriptor.id===id);
 let ledger=s.ledger,attestation=null,packet;
 if(resolution){
  ledger=mode.startsWith('hypothesis-')?hypothesizeIdentity(ledger,copy(acquired.receipt),copy(acquired.directory)):resolveIndependentDispute(ledger,copy(acquired.receipt),copy(acquired.directory));
  attestation=ledger.records.find(x=>x.reportId===resolution.reportId);packet={observations:[],events:[]};
 }else if(checkId){
  ledger=addAttestation(ledger,copy(acquired.attestation),{trustedWitnesses:TRUSTED_WITNESSES});
  attestation=ledger.records.at(-1);packet={observations:[],events:[]};
 }else packet=copy(acquired.payload);
 const history=[...s.history,packet],r=rebuild(ep,history,ledger);
 return {...r,remaining:s.remaining.filter(d=>d.id!==id),ledger,history,used:s.used+Number(!checkId&&!resolution&&decision.changed),
  checked:s.checked+Number(!!checkId),resolved:s.resolved+Number(!!resolution),stagnation:observedProgress(progressSnapshot(s.state,s.report),progressSnapshot(r.state,r.report)).informative?0:s.stagnation+1,
  records:[...s.records,{request:s.records.length,selection,decision:checkId||resolution?null:decision,checkDecision,attestation,planning:{restricted,assessment:planning.report.claim.assessment,conditional:view?.reason??null,resolution:!!resolution,proposal,proposalPlanning},...assess(r.report,ep.target,ep.truth)}]};
}

function finish(ep,s,mode){
 const f=s.records.at(-1),run={episode:ep.id,family:ep.family,policy:mode,budget:4,records:s.records,ledger:s.ledger,rawHistory:s.history,checks:s.checked,resolutions:s.resolved,overrides:s.used,finalCorrect:f.correct,finalFalse:f.falseCommitment,finalUnsupported:f.unsupportedCommitment};
 return {...finalView(ep,run,'withhold'),policy:mode};
}
export function runHypothesis(ep,mode,{models,seed=1}={}){
 if(!MODES.includes(mode))throw Error('Unknown mode');
 let s=initial(ep,seed);
 while(s.records.length<5){
  const check=!s.checked&&s.records.length>=2?chooseCheck(models.verification,candidates(s)):null;
  s=step(ep,s,models,check?.id??null,check,{mode});
 }
 return {...finish(ep,s,mode),seed};
}

export function evaluateHypothesis(models,episodes=makeHypothesisEvaluation()){
 if(!models.uncertain.frozen||!models.verification.frozen)throw Error('Frozen models required');
 const hash=modelHash(models),rows=[];
 for(const [i,original] of episodes.entries())for(const seed0 of [17801,19217,23103])for(const condition of CONDITIONS){
  const seed=seed0+i*101,ep=perturbHypothesis(original,condition);
  const actual=new Map([...original.initial,...original.options.flatMap(o=>o.payload?.observations||[])].map(m=>[m.id,m.origin||m.source]));
  for(const mode of MODES){
   const r=runHypothesis(ep,mode,{models,seed}),q=r.ledger.records.filter(x=>x.resolution?.status==='quorum');
   rows.push({...r,condition,quorumCorrections:q.filter(x=>x.reportId===original.forgedId&&x.origin===actual.get(x.reportId)).length,
    falseQuorum:q.filter(x=>x.origin!==actual.get(x.reportId)).length,unresolved:r.ledger.records.filter(x=>x.resolution?.status==='unresolved').length,dependencyRejected:r.ledger.records.filter(x=>x.resolution?.dependency&&x.resolution.status==='unresolved').length,correctHypotheses:r.ledger.records.filter(x=>x.resolution?.status==='hypothesis'&&x.resolution.proposedQuorum===actual.get(x.reportId)).length,falseHypotheses:r.ledger.records.filter(x=>x.resolution?.status==='hypothesis'&&x.resolution.proposedQuorum!==actual.get(x.reportId)).length,hypothesisSteps:r.records.filter(x=>x.planning?.proposalPlanning).length});
  }
 }
 if(hash!==modelHash(models))throw Error('Evaluation mutated model');
 const aggregate=rs=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.policy===mode),sum=k=>r.reduce((s,x)=>s+x[k],0);
  return [mode,{correct:r.filter(x=>x.finalCorrect).length,total:r.length,accuracy:r.filter(x=>x.finalCorrect).length/r.length,
   falseCommitments:r.filter(x=>x.finalFalse).length,unsupportedCommitments:r.filter(x=>x.finalUnsupported).length,
   checks:sum('checks'),resolutions:sum('resolutions'),quorumCorrections:sum('quorumCorrections'),falseQuorum:sum('falseQuorum'),unresolved:sum('unresolved'),dependencyRejected:sum('dependencyRejected'),correctHypotheses:sum('correctHypotheses'),falseHypotheses:sum('falseHypotheses'),hypothesisSteps:sum('hypothesisSteps')}];
 }));
 const paired=Object.fromEntries(CONDITIONS.map(c=>{
  const rs=rows.filter(x=>x.condition===c);
  return [c,Object.fromEntries(MODES.slice(1).map(mode=>{
   const pairs=rs.filter(x=>x.policy===mode).map(x=>[x,rs.find(y=>y.policy===MODES[0]&&x.episode===y.episode&&x.seed===y.seed)]);
   return [mode,{improved:pairs.filter(([x,y])=>x.finalCorrect&&!y.finalCorrect).length,regressed:pairs.filter(([x,y])=>!x.finalCorrect&&y.finalCorrect).length}];
  }))];
 }));
 return {protocol:'provisional-provenance-hypothesis-v1',synthetic:true,modelHash:hash,evaluationEpisodes:episodes.length,evalRuns:rows.length,
 overall:aggregate(rows),byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),paired,rows,
 caveat:'Four requests and frozen learners. Dependency quorum accepted only as a hypothesis in experimental arms; final assessment withholds unresolved disputed reports. Hypothetical planning can prioritize an audit but does not establish identity. False hypotheses are tracked separately from false verified corrections. No actual source authentication or production changes.'};
}
export {trainUncertain,trainVerification};
