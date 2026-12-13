// Matched branch learning for uncertainty-aware lineage; preserve previous controls.
import {start} from './switch-value-benchmark.mjs';
import {activeId,advanceLead,finish} from './action-value-benchmark.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeAdaptiveEvaluation} from './adaptive-threshold-evaluation.mjs';
import {makeActionEvaluation} from './action-value-evaluation.mjs';
import {CONDITIONS,perturbDescriptors} from './relational-robustness-fixtures.mjs';
import {makeUncertainEvaluation} from './uncertain-lineage-evaluation.mjs';
import {relationalFeatures,emptyRelational,observeRelational,freezeRelational,chooseRelational} from './cognitive-relational-action.mjs';
import {uncertainFeatures} from './cognitive-uncertain-lineage.mjs';
import {progressSnapshot,observedProgress} from './cognitive-adaptive-threshold.mjs';
import {runRelational,oracleDiagnostic} from './relational-action-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {utility} from './cognitive-switch-value.mjs';
const originalTraining=()=>[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeAdaptiveEvaluation(),...makeActionEvaluation()];
export function trainUncertain(episodes=originalTraining()){
 const old=emptyRelational(),uncertain=emptyRelational(),traces=[];
 const variants=[...episodes,...episodes.map((e,i)=>({...perturbDescriptors(e,CONDITIONS[1+i%2],8317+i*113),id:e.id+'_repeat'}))];
 for(const [i,ep] of variants.entries()){
  const seed=3309+i*113;let s=start(ep,seed),stagnation=0;
  for(let j=0;j<4;j++){
   const oldF=relationalFeatures(s.remaining,s.state,s.report,4-j,stagnation);
   const newF=uncertainFeatures(s.remaining,s.state,s.report,4-j,stagnation);
   const baseId=activeId(s),base=finish(ep,s,baseId);
   for(const d of s.remaining.filter(d=>d.id!==baseId)){
    const alt=finish(ep,s,d.id),id='train_'+i+'_'+j+'_'+d.id;
    const grade={id,baseId,altId:d.id,base:base.outcome,alternative:alt.outcome,grader:'synthetic:external_fixture_grader'};
    observeRelational(old,{...grade,features:oldF});
    observeRelational(uncertain,{...grade,features:newF});
    traces.push({id,episode:ep.id,seed,prefix:s.records.slice(1).map(r=>r.selection.id),base:base.actions,alternative:alt.actions,baseOutcome:base.outcome,altOutcome:alt.outcome});
   }
   const before=progressSnapshot(s.state,s.report);
   s=advanceLead(ep,s,baseId);
   stagnation=observedProgress(before,progressSnapshot(s.state,s.report)).informative?0:stagnation+1;
  }
 }
 return {models:{robust:freezeRelational(old),uncertain:freezeRelational(uncertain)},traces};
}
export function runUncertain(ep,mode,{models,seed=1}={}){
 if(mode==='active')return runRelational(ep,'active',{models:{},seed});
 if(mode==='robust')return runRelational(ep,'relational',{models:{relational:models.robust},seed});
 const representation=mode!=='soft-gate-only',softGate=mode!=='representation-only';
 if(!['soft-gate-only','representation-only','uncertain'].includes(mode))throw Error('Unknown mode');
 let s=start(ep,seed),stagnation=0,used=0;
 for(let j=0;j<4;j++){
  const baseId=activeId(s),features=uncertainFeatures(s.remaining,s.state,s.report,4-j,stagnation,{representation,softGate});
  const decision=chooseRelational(representation?models.uncertain:models.robust,features,baseId,used);
  const before=progressSnapshot(s.state,s.report);
  s=advanceLead(ep,s,decision.id,decision);used+=Number(decision.changed);
  stagnation=observedProgress(before,progressSnapshot(s.state,s.report)).informative?0:stagnation+1;
 }
 const f=s.records.at(-1);
 return {episode:ep.id,family:ep.family,policy:mode,seed,budget:4,records:s.records,firstCorrect:s.records.find(r=>r.correct)?.request??null,
 finalCorrect:f.correct,finalFalse:f.falseCommitment,finalUnsupported:f.unsupportedCommitment,switches:0,overrides:used};
}
export function evaluateUncertain(models,episodes=makeUncertainEvaluation()){
 if(!Object.values(models).every(m=>m.frozen))throw Error('Frozen models required');
 const hash=modelHash(models),rows=[],oracle=[],modes=['active','robust','soft-gate-only','representation-only','uncertain'];
 for(const [i,ep] of episodes.entries())for(const seed0 of [8801,10217,14103]){
  const seed=seed0+i*101;
  for(const condition of CONDITIONS){
   const e=perturbDescriptors(ep,condition,seed+1729);
   for(const mode of modes)rows.push({...runUncertain(e,mode,{models,seed}),policy:mode,condition});
   oracle.push({...oracleDiagnostic(e,seed),condition});
  }
 }
 if(modelHash(models)!==hash)throw Error('Evaluation mutated models');
 const aggregate=rs=>Object.fromEntries(modes.map(p=>{
  const r=rs.filter(x=>x.policy===p),n=r.length;
  return [p,{correct:r.filter(x=>x.finalCorrect).length,total:n,accuracy:r.filter(x=>x.finalCorrect).length/n,
   falseCommitments:r.filter(x=>x.finalFalse).length,unsupportedCommitments:r.filter(x=>x.finalUnsupported).length,
   overrides:r.reduce((s,x)=>s+(x.overrides||0),0),
   newlyEligibleOverrides:r.flatMap(x=>x.records).filter(x=>x.override&&x.decision.features.classes.find(c=>c.id===x.selection.id)?.couldLink).length,
   netReward:r.reduce((s,x)=>s+utility({correct:x.finalCorrect,falseCommitment:x.finalFalse,unsupportedCommitment:x.finalUnsupported})-.08*(x.overrides||0),0)/n}];
 }));
 const paired={};
 for(const condition of CONDITIONS){
  const rs=rows.filter(r=>r.condition===condition);
  paired[condition]=Object.fromEntries(modes.filter(m=>m!=='uncertain').map(m=>{
   const diffs=rs.filter(r=>r.policy==='uncertain').map(r=>Number(r.finalCorrect)-Number(rs.find(x=>x.episode===r.episode&&x.seed===r.seed&&x.policy===m).finalCorrect));
   return [m,{improved:diffs.filter(x=>x===1).length,regressed:diffs.filter(x=>x===-1).length}];
  }));
 }
 return {protocol:'uncertain-lineage-v1',synthetic:true,modelHash:hash,trainingGrades:Object.fromEntries(Object.entries(models).map(([k,m])=>[k,m.grades.length])),
 evaluationEpisodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),
 oracleByCondition:Object.fromEntries(CONDITIONS.map(c=>{const r=oracle.filter(x=>x.condition===c);return [c,{runs:r.length,activeCorrect:r.filter(x=>x.baseCorrect).length,anySingleOverrideCorrect:r.filter(x=>x.anyCorrect).length}]})),
 paired,rows,oracle,caveat:'Explicit missing-lineage convention, not hidden corruption label. Unknown linkage is a possibility, never a recovered origin. Same training branches, one override and four requests. Unmarked mislinks cannot be recognized directly. Synthetic evaluation only.'};
}
