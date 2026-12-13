import {buildEnvironments,summarizeEnvironments,rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {emptyOutcomeModel,observeOutcome,freezeOutcome,chooseOutcome,outcomeWeights} from './cognitive-assumption-outcome.mjs';
import {resolutionFeatures} from './cognitive-assumption-value.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
import {makeRobustEvaluation,omitWitnesses,CONDITIONS} from './assumption-robust-evaluation.mjs';
import {robustWeights,chooseRobust} from './cognitive-assumption-robust.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {assess} from './hybrid-planner-benchmark.mjs';
const MODES=['uniform','learned','floor','augmented','robust','robust-cost'];
export function trainOutcome(episodes=[...makeAssumptionEvaluation(),...makeResolutionEvaluation()]){
 const model=emptyOutcomeModel();
 for(const ep of episodes){
  const t=buildEnvironments(ep.input);
  if(!t.complete)throw Error('Training table incomplete');
  for(const id of t.ids)observeOutcome(model,ep.input,t,id,ep.truthOrigins[id]);
 }
 return freezeOutcome(model);
}
export function trainRobust(episodes=[...makeAssumptionEvaluation(),...makeResolutionEvaluation()]){
 const augmented=[...episodes];
 for(const [i,ep] of episodes.entries()){
  const variant=omitWitnesses(ep,'eligible-omission',i);
  if(variant.omitted)augmented.push(variant);
 }
 return {original:trainOutcome(episodes),augmented:trainOutcome(augmented)};
}
export function evaluateRobust(models,episodes=makeRobustEvaluation()){
 if(!models.original.frozen||!models.augmented.frozen)throw Error('Frozen models required');
 const hash=modelHash(models),rows=[],oracles=[],calibration=[];
 for(const [i,original] of episodes.entries())for(const condition of CONDITIONS){
  const ep=omitWitnesses(original,condition,i);
  const t=buildEnvironments(ep.input);
  if(!t.complete)throw Error('Incomplete evaluation table');
  if(!t.worlds.some(w=>t.ids.every(id=>w.assumptions[id]===ep.truthOrigins[id])))throw Error('True environment absent');
  const before=summarizeEnvironments(t),target=rawAssessment(resolvedInput(ep.input,ep.truthOrigins));
  const choices=[null,...t.ids].map(id=>({id,correct:summarizeEnvironments(t,id?{[id]:ep.truthOrigins[id]}:{}).assessment===target}));
  oracles.push({episode:ep.id,condition,choices,anyCorrect:choices.some(x=>x.correct),zeroCostCorrect:choices[0].correct});
  for(const mode of MODES){
   const decision=chooseRobust(ep.input,t,models,mode);
   const after=summarizeEnvironments(t,decision.id?{[decision.id]:ep.truthOrigins[decision.id]}:{});
   const grade=assess({claim:{assessment:after.assessment,activeMemoryIds:[],excluded:[]}},target,ep.truth);
   rows.push({episode:ep.id,condition,omitted:ep.omitted,family:ep.family,mode,decision,before:before.assessment,after:after.assessment,target,
    correct:grade.correct,falseCommitment:grade.falseCommitment,unsupported:grade.unsupportedCommitment,
    request:Number(!!decision.id),abstained:after.assessment==='provenance-undetermined',
    wastedRequest:!!decision.id&&!choices.some(x=>x.correct)});
   for(const f of resolutionFeatures(t)){
    const weights=robustWeights(ep.input,t,f.id,models,mode==='robust-cost'?'robust':mode);
    const p=weights[ep.truthOrigins[f.id]],success=f.outcomes.reduce((s,o)=>s+Number(o.invariant)*weights[o.origin],0);
    const actual=choices.find(x=>x.id===f.id).correct;
    const witnessed=ep.input.ledger.records.find(r=>r.reportId===f.id).witnesses.some(w=>w.origin===ep.truthOrigins[f.id]);
    calibration.push({episode:ep.id,condition,id:f.id,mode,witnessed,probability:p,successProbability:success,actual,logLoss:-Math.log(Math.max(1e-12,p)),brier:(success-Number(actual))**2});
   }
  }
 }
 if(hash!==modelHash(models))throw Error('Evaluation mutated model');
 const aggregate=rs=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.mode===mode);
  return [mode,{correct:r.filter(x=>x.correct).length,total:r.length,accuracy:r.filter(x=>x.correct).length/r.length,
   requests:r.reduce((s,x)=>s+x.request,0),netUtility:r.reduce((s,x)=>s+Number(x.correct)-.15*x.request,0),wastedRequests:r.filter(x=>x.wastedRequest).length,
   falseCommitments:r.filter(x=>x.falseCommitment).length,unsupportedCommitments:r.filter(x=>x.unsupported).length,abstentions:r.filter(x=>x.abstained).length}];
 }));
 const score=cs=>Object.fromEntries(MODES.map(mode=>{
  const c=cs.filter(x=>x.mode===mode);return [mode,{count:c.length,meanLogLoss:c.reduce((s,x)=>s+x.logLoss,0)/Math.max(1,c.length),meanBrier:c.reduce((s,x)=>s+x.brier,0)/Math.max(1,c.length)}];
 }));
 const paired=Object.fromEntries(MODES.filter(m=>m!=='learned').map(mode=>{
  const ps=rows.filter(x=>x.mode===mode).map(x=>[x,rows.find(y=>y.mode==='learned'&&x.episode===y.episode&&x.condition===y.condition)]);
  return [mode,{improved:ps.filter(([x,y])=>x.correct&&!y.correct).length,regressed:ps.filter(([x,y])=>!x.correct&&y.correct).length,changedActions:ps.filter(([x,y])=>x.decision.id!==y.decision.id).length}];
 }));
 return {protocol:'robust-assumption-outcome-v1',synthetic:true,modelHash:hash,trainingObservations:{original:models.original.observations,augmented:models.augmented.observations},episodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),
 byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),byFamily:Object.fromEntries([...new Set(rows.map(r=>r.family))].map(f=>[f,aggregate(rows.filter(r=>r.family===f))])),paired,
 oracle:{total:oracles.length,anyCorrect:oracles.filter(o=>o.anyCorrect).length,zeroCostCorrect:oracles.filter(o=>o.zeroCostCorrect).length},
 calibration:{overall:score(calibration),witnessed:score(calibration.filter(x=>x.witnessed)),unwitnessed:score(calibration.filter(x=>!x.witnessed))},rows,oracles,calibrationRows:calibration,
 caveat:'Earlier training streams only; augmentation changes witness claims where true identities remain explicitly observed elsewhere. 72 new streams, three matched omission conditions. 15% uniform mixture and cost predeclared, not tuned on held-out results. One optional correct external resolution. No pruning worlds, real authentication or production changes.'};
}
