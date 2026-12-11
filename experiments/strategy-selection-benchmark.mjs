// Training uses completed synthetic trials with externally supplied fixture grades.
// Evaluation freezes all estimates; no evaluation reward enters the model.
import {createHash} from 'node:crypto';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeStrategyEvaluation} from './strategy-selection-evaluation.mjs';
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {runEpisode,summarize} from './hybrid-planner-benchmark.mjs';
import {POLICIES,observableContext,emptyStrategyModel,observeStrategy,freezeStrategy,chooseStrategy} from './cognitive-strategy-self-model.mjs';
export function initialContext(ep){
 const r=runTemporalCycle(emptyTemporalCycle(),{claim:structuredClone(ep.claim),observations:structuredClone(ep.initial),events:structuredClone(ep.initialEvents)});
 return observableContext(ep.options.map(o=>structuredClone(o.descriptor)),r.state,r.report);
}
export function trainStrategies(episodes=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes()]){
 let model=emptyStrategyModel();
 for(const [i,ep] of episodes.entries()){
  const context=initialContext(ep);
  // Every policy receives exactly one trial per scenario with the same order seed.
  for(const policy of POLICIES){
   const r=runEpisode(ep,policy,{budget:4,seed:733+i*101});
   model=observeStrategy(model,{id:'train_'+i+'_'+policy,context,policy,correct:r.finalCorrect,
    falseCommitment:r.finalFalse,unsupportedCommitment:r.finalUnsupported,firstCorrect:r.firstCorrect,budget:4,grader:'synthetic:external_fixture_grader'});
  }
 }
 return freezeStrategy(model);
}
export const modelHash=m=>createHash('sha256').update(JSON.stringify(m)).digest('hex');
export function evaluateStrategies(model,episodes=makeStrategyEvaluation()){
 if(!model.frozen)throw Error('Evaluation requires a frozen model');
 const hash=modelHash(model),rows=[],seeds=[1801,3217,7103],policies=[...POLICIES,'global-learned','context-learned'];
 for(const [i,ep] of episodes.entries()){
  const context=initialContext(ep);
  const contextual=chooseStrategy(model,context),global=chooseStrategy(model,context,{globalOnly:true});
  for(const seed of seeds){
   // Controls get identical evaluation evidence budgets and ordering.
   const paired=new Map(POLICIES.map(p=>[p,runEpisode(ep,p,{budget:4,seed:seed+i*101})]));
   for(const policy of policies){
    const choice=policy==='context-learned'?contextual:policy==='global-learned'?global:null;
    const selected=choice?choice.policy:policy;
    rows.push({...paired.get(selected),policy,selected,context,choice});
   }
  }
 }
 if(modelHash(model)!==hash)throw Error('Evaluation mutated strategy model');
 const aggregate=rs=>Object.fromEntries(policies.map(p=>{
  const subset=rs.filter(r=>r.policy===p);
  return [p,{...summarize(subset),strategyCounts:Object.fromEntries(POLICIES.map(k=>[k,subset.filter(r=>r.selected===k).length]))}];
 }));
 return {protocol:'frozen-contextual-strategy-v1',synthetic:true,trainingGrades:model.observations.length,trainingEpisodes:model.observations.length/POLICIES.length,
  evaluationEpisodes:episodes.length,evaluationSeeds:seeds,evalRuns:rows.length,budget:4,modelHash:hash,
  overall:aggregate(rows),byFamily:Object.fromEntries([...new Set(episodes.map(e=>e.family))].map(f=>[f,aggregate(rows.filter(r=>r.family===f))])),
  byContext:Object.fromEntries([...new Set(rows.map(r=>r.context))].map(c=>[c,aggregate(rows.filter(r=>r.context===c))])),
  decisions:Object.fromEntries([...new Set(rows.map(r=>r.context))].map(c=>[c,chooseStrategy(model,c)])),rows,
  caveat:'Externally graded means fixture evaluator, not independent human evaluation. Training includes seven separate trials per scenario; frozen global learned control uses same grades. Context features are coarse and hand-designed; evaluation uses separately authored synthetic structures, not independent real-world data. Strategy fixed for each episode; no evaluation learning or extra queries.'};
}
