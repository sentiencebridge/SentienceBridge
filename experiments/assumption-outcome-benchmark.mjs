import {buildEnvironments,summarizeEnvironments,rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {emptyOutcomeModel,observeOutcome,freezeOutcome,chooseOutcome,outcomeWeights} from './cognitive-assumption-outcome.mjs';
import {resolutionFeatures} from './cognitive-assumption-value.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
import {makeOutcomeEvaluation} from './assumption-outcome-evaluation.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {assess} from './hybrid-planner-benchmark.mjs';
const MODES=['uniform','bounded-uniform','witness','learned'];
export function trainOutcome(episodes=[...makeAssumptionEvaluation(),...makeResolutionEvaluation()]){
 const model=emptyOutcomeModel();
 for(const ep of episodes){
  const t=buildEnvironments(ep.input);
  if(!t.complete)throw Error('Training table incomplete');
  for(const id of t.ids)observeOutcome(model,ep.input,t,id,ep.truthOrigins[id]);
 }
 return freezeOutcome(model);
}
export function evaluateOutcomes(model,episodes=makeOutcomeEvaluation()){
 if(!model.frozen)throw Error('Frozen model required');
 const hash=modelHash(model),rows=[],oracles=[],calibration=[];
 for(const ep of episodes){
  const t=buildEnvironments(ep.input);
  if(!t.complete)throw Error('Incomplete evaluation table');
  if(!t.worlds.some(w=>t.ids.every(id=>w.assumptions[id]===ep.truthOrigins[id])))throw Error('True environment absent');
  const before=summarizeEnvironments(t),target=rawAssessment(resolvedInput(ep.input,ep.truthOrigins));
  const choices=[null,...t.ids].map(id=>({id,correct:summarizeEnvironments(t,id?{[id]:ep.truthOrigins[id]}:{}).assessment===target}));
  oracles.push({episode:ep.id,choices,anyCorrect:choices.some(x=>x.correct),zeroCostCorrect:choices[0].correct});
  for(const mode of MODES){
   const decision=chooseOutcome(ep.input,t,model,mode);
   const after=summarizeEnvironments(t,decision.id?{[decision.id]:ep.truthOrigins[decision.id]}:{});
   const grade=assess({claim:{assessment:after.assessment,activeMemoryIds:[],excluded:[]}},target,ep.truth);
   rows.push({episode:ep.id,family:ep.family,mode,decision,before:before.assessment,after:after.assessment,target,
    correct:grade.correct,falseCommitment:grade.falseCommitment,unsupported:grade.unsupportedCommitment,
    request:Number(!!decision.id),abstained:after.assessment==='provenance-undetermined',
    wastedRequest:!!decision.id&&!choices.some(x=>x.correct)});
   for(const f of resolutionFeatures(t)){
    const weights=['uniform','bounded-uniform'].includes(mode)?Object.fromEntries(f.outcomes.map(o=>[o.origin,o.worlds/t.worlds.length])):outcomeWeights(ep.input,t,f.id,model,mode);
    const p=weights[ep.truthOrigins[f.id]],success=f.outcomes.reduce((s,o)=>s+Number(o.invariant)*weights[o.origin],0);
    const actual=choices.find(x=>x.id===f.id).correct;
    const witnessed=ep.input.ledger.records.find(r=>r.reportId===f.id).witnesses.some(w=>w.origin===ep.truthOrigins[f.id]);
    calibration.push({episode:ep.id,id:f.id,mode,witnessed,probability:p,successProbability:success,actual,logLoss:-Math.log(Math.max(1e-12,p)),brier:(success-Number(actual))**2});
   }
  }
 }
 if(hash!==modelHash(model))throw Error('Evaluation mutated model');
 const aggregate=rs=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.mode===mode);
  return [mode,{correct:r.filter(x=>x.correct).length,total:r.length,accuracy:r.filter(x=>x.correct).length/r.length,
   requests:r.reduce((s,x)=>s+x.request,0),wastedRequests:r.filter(x=>x.wastedRequest).length,
   falseCommitments:r.filter(x=>x.falseCommitment).length,unsupportedCommitments:r.filter(x=>x.unsupported).length,abstentions:r.filter(x=>x.abstained).length}];
 }));
 const score=cs=>Object.fromEntries(MODES.map(mode=>{
  const c=cs.filter(x=>x.mode===mode);return [mode,{count:c.length,meanLogLoss:c.reduce((s,x)=>s+x.logLoss,0)/Math.max(1,c.length),meanBrier:c.reduce((s,x)=>s+x.brier,0)/Math.max(1,c.length)}];
 }));
 const paired=Object.fromEntries(MODES.slice(1).map(mode=>{
  const ps=rows.filter(x=>x.mode===mode).map(x=>[x,rows.find(y=>y.mode==='uniform'&&x.episode===y.episode)]);
  return [mode,{improved:ps.filter(([x,y])=>x.correct&&!y.correct).length,regressed:ps.filter(([x,y])=>!x.correct&&y.correct).length,changedActions:ps.filter(([x,y])=>x.decision.id!==y.decision.id).length}];
 }));
 return {protocol:'learned-assumption-outcome-v1',synthetic:true,modelHash:hash,trainingObservations:model.observations,episodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),
 byFamily:Object.fromEntries([...new Set(rows.map(r=>r.family))].map(f=>[f,aggregate(rows.filter(r=>r.family===f))])),paired,
 oracle:{total:oracles.length,anyCorrect:oracles.filter(o=>o.anyCorrect).length,zeroCostCorrect:oracles.filter(o=>o.zeroCostCorrect).length},
 calibration:{overall:score(calibration),witnessed:score(calibration.filter(x=>x.witnessed)),unwitnessed:score(calibration.filter(x=>!x.witnessed))},rows,oracles,calibrationRows:calibration,
 caveat:'Training uses earlier fixtures only. New 72 synthetic streams evaluated once each, one optional correct external resolution. Learned smoothed group scores guide query choice but never prune possible worlds. Outcome likelihoods are not calibrated real-world probabilities; training has no hidden true identities, evaluation includes some. Oracle uses hidden truth. No production changes.'};
}
