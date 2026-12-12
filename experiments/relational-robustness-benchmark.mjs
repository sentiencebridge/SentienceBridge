// Robustness training changes only observable lead metadata. Matched clean
// duplication has the same scenario count, branch count and order seeds.
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeAdaptiveEvaluation} from './adaptive-threshold-evaluation.mjs';
import {makeActionEvaluation} from './action-value-evaluation.mjs';
import {trainRelational,runRelational,oracleDiagnostic} from './relational-action-benchmark.mjs';
import {CONDITIONS,perturbDescriptors,makeRobustEvaluation} from './relational-robustness-fixtures.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {utility} from './cognitive-switch-value.mjs';
const training=()=>[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeAdaptiveEvaluation(),...makeActionEvaluation()];
export function trainRobust(episodes=training()){
 const clean=episodes.map(e=>structuredClone(e));
 const repeat=clean.map(e=>({...structuredClone(e),id:e.id+'_repeat'}));
 const noisy=clean.map((e,i)=>({...perturbDescriptors(e,CONDITIONS[1+i%2],8317+i*113),id:e.id+'_repeat'}));
 const original=trainRelational(clean);
 const matched=trainRelational([...clean,...repeat]);
 const robust=trainRelational([...clean,...noisy]);
 return {models:{original:original.relational,matched:matched.relational,robust:robust.relational},
 traces:{original:original.traces,matched:matched.traces,robust:robust.traces}};
}
export function evaluateRobust(models,episodes=makeRobustEvaluation()){
 if(!Object.values(models).every(m=>m.frozen))throw Error('Frozen models required');
 const hash=modelHash(models),rows=[],oracle=[],modes=['active','original','matched','robust'];
 for(const [i,ep] of episodes.entries())for(const seed0 of [7801,9217,13103]){
  const seed=seed0+i*101;
  for(const condition of CONDITIONS){
   const e=perturbDescriptors(ep,condition,seed+1729);
   for(const mode of modes){
    const r=mode==='active'?runRelational(e,'active',{models:{},seed}):runRelational(e,'relational',{models:{relational:models[mode]},seed});
    rows.push({...r,policy:mode,condition});
   }
   oracle.push({...oracleDiagnostic(e,seed),condition});
  }
 }
 if(modelHash(models)!==hash)throw Error('Evaluation mutated models');
 const aggregate=rs=>Object.fromEntries(modes.map(p=>{
  const r=rs.filter(x=>x.policy===p),n=r.length;
  return [p,{correct:r.filter(x=>x.finalCorrect).length,total:n,accuracy:r.filter(x=>x.finalCorrect).length/n,
   falseCommitments:r.filter(x=>x.finalFalse).length,unsupportedCommitments:r.filter(x=>x.finalUnsupported).length,
   overrides:r.reduce((s,x)=>s+(x.overrides||0),0),netReward:r.reduce((s,x)=>s+utility({correct:x.finalCorrect,falseCommitment:x.finalFalse,unsupportedCommitment:x.finalUnsupported})-.08*(x.overrides||0),0)/n}];
 }));
 const paired={};
 for(const condition of CONDITIONS){
  const rs=rows.filter(r=>r.condition===condition);
  const diffs=rs.filter(r=>r.policy==='robust').map(r=>Number(r.finalCorrect)-Number(rs.find(x=>x.episode===r.episode&&x.seed===r.seed&&x.policy==='matched').finalCorrect));
  paired[condition]={improved:diffs.filter(x=>x===1).length,regressed:diffs.filter(x=>x===-1).length};
 }
 return {protocol:'relational-metadata-robustness-v1',synthetic:true,modelHash:hash,trainingGrades:Object.fromEntries(Object.entries(models).map(([k,m])=>[k,m.grades.length])),
 evaluationEpisodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),
 oracleByCondition:Object.fromEntries(CONDITIONS.map(c=>{const r=oracle.filter(x=>x.condition===c);return [c,{runs:r.length,activeCorrect:r.filter(x=>x.baseCorrect).length,anySingleOverrideCorrect:r.filter(x=>x.anyCorrect).length}]})),
 paired,rows,oracle,caveat:'Corrupted descriptors are synthetic errors only; acquired payloads and grading are identical. Matched clean repetition controls training count but not diversity. Old relational model is retrained deterministically on its original data. No evaluation learning or real-world deployment.'};
}
