// Learn from completed fixed-policy trajectories, then evaluate frozen switching.
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {selectLead,assess,summarize} from './hybrid-planner-benchmark.mjs';
import {planResearch} from './cognitive-research-planner.mjs';
import {hybridPlan} from './cognitive-hybrid-planner.mjs';
import {makeAcquisitionEpisodes,shuffle} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeDynamicEvaluation} from './dynamic-strategy-evaluation.mjs';
import {POLICIES,emptyStrategyModel,observeStrategy,freezeStrategy,chooseStrategy} from './cognitive-strategy-self-model.mjs';
import {emptyDynamicModel,addCompletedTrajectory,freezeDynamic,chooseDynamic,observableContext} from './cognitive-dynamic-strategy.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const copy=structuredClone;
export function runDynamicEpisode(ep,mode,{seed=1,models=null}={}){
 const budget=4;
 let {state,report}=runTemporalCycle(emptyTemporalCycle(),{claim:copy(ep.claim),observations:copy(ep.initial),events:copy(ep.initialEvents)});
 const options=shuffle(ep.options,seed),remaining=copy(options.map(o=>o.descriptor));
 const records=[{request:0,selection:null,payloadCounts:{observations:0,events:0},...assess(report,ep.target,ep.truth)}];
 let previous=null,initial=null;
 for(let request=1;request<=budget;request++){
  const context=observableContext(remaining,state,report),left=budget-request+1;
  let decision=null,policy=mode;
  if(mode==='static-learned'||mode==='dynamic'){
   if(!models)throw Error('Missing learned models');
   initial??=chooseStrategy(models.static,context).policy;
   if(mode==='dynamic'){
    decision=chooseDynamic(models.dynamic,models.static,context,left,previous);
    policy=decision.policy;
   }else policy=initial;
  }
  const plan=['hybrid-one','hybrid-two'].includes(policy)?hybridPlan(copy(remaining),copy(state),copy(report),left,{horizon:policy==='hybrid-one'?1:2}):
   ['one-step','two-step'].includes(policy)?planResearch(copy(remaining),copy(state),copy(report),left,{horizon:policy==='one-step'?1:2}):null;
  const id=plan?plan.id:selectLead(policy,copy(remaining),copy(state),copy(report));
  const index=remaining.findIndex(d=>d.id===id);
  if(index<0)throw Error('Unavailable lead');
  const selection=remaining.splice(index,1)[0],packet=options.find(o=>o.descriptor.id===id).payload;
  const switched=previous!==null&&previous!==policy;
  previous=policy;
  const r=runTemporalCycle(state,{claim:copy(ep.claim),...copy(packet)});state=r.state;report=r.report;
  records.push({request,context,policy,switched,decision,selection,plan,payloadCounts:{observations:packet.observations.length,events:packet.events.length},...assess(report,ep.target,ep.truth)});
 }
 return {episode:ep.id,family:ep.family,policy:mode,seed,budget,records,firstCorrect:records.find(r=>r.correct)?.request??null,
 finalCorrect:records.at(-1).correct,finalFalse:records.at(-1).falseCommitment,finalUnsupported:records.at(-1).unsupportedCommitment,
 switches:records.filter(r=>r.switched).length};
}
export function trainDynamic(episodes=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes()]){
 let stat=emptyStrategyModel(),dyn=emptyDynamicModel();
 for(const [i,ep] of episodes.entries())for(const policy of POLICIES){
  const r=runDynamicEpisode(ep,policy,{seed:733+i*101});
  const grade={id:'train_'+i+'_'+policy,policy,correct:r.finalCorrect,falseCommitment:r.finalFalse,unsupportedCommitment:r.finalUnsupported,grader:'synthetic:external_fixture_grader'};
  const contexts=r.records.slice(1).map(x=>x.context);
  stat=observeStrategy(stat,{...grade,context:contexts[0],firstCorrect:r.firstCorrect,budget:4});
  dyn=addCompletedTrajectory(dyn,{...grade,contexts});
 }
 return {static:freezeStrategy(stat),dynamic:freezeDynamic(dyn)};
}
export function evaluateDynamic(models,episodes=makeDynamicEvaluation()){
 if(!models.static.frozen||!models.dynamic.frozen)throw Error('Frozen evaluation required');
 const hash=modelHash(models),modes=[...POLICIES,'static-learned','dynamic'],seeds=[2801,4217,8103],rows=[];
 for(const [i,ep] of episodes.entries())for(const seed of seeds)for(const mode of modes)
  rows.push(runDynamicEpisode(ep,mode,{seed:seed+i*101,models}));
 if(modelHash(models)!==hash)throw Error('Evaluation mutated learned models');
 const aggregate=rs=>Object.fromEntries(modes.map(mode=>{
  const subset=rs.filter(r=>r.policy===mode),actions=subset.flatMap(r=>r.records.slice(1));
  return [mode,{...summarize(subset),switches:subset.reduce((n,r)=>n+r.switches,0),switchedRuns:subset.filter(r=>r.switches>0).length,
  policyActions:Object.fromEntries(POLICIES.map(p=>[p,actions.filter(a=>a.policy===p).length]))}];
 }));
 const pairs=rows.filter(r=>r.policy==='dynamic').map(d=>{
  const s=rows.find(r=>r.policy==='static-learned'&&r.episode===d.episode&&r.seed===d.seed);
  return {episode:d.episode,seed:d.seed,switched:d.switches>0,improved:d.finalCorrect&&!s.finalCorrect,regressed:!d.finalCorrect&&s.finalCorrect};
 });
 return {protocol:'dynamic-metacognition-v1',synthetic:true,modelHash:hash,trainingGrades:models.dynamic.grades.length,
 trainingDecisionRecords:models.dynamic.grades.length*4,evaluationEpisodes:episodes.length,evalRuns:rows.length,budget:4,
 overall:aggregate(rows),byFamily:Object.fromEntries([...new Set(episodes.map(e=>e.family))].map(f=>[f,aggregate(rows.filter(r=>r.family===f))])),
 paired:{improved:pairs.filter(p=>p.improved).length,regressed:pairs.filter(p=>p.regressed).length},rows,
 caveat:'Fixed-policy suffix returns are observational estimates, not counterfactual switching returns. Coarse context, reward, hysteresis, and synthetic scenarios are authored. Frozen models do not learn during evaluation. No hidden answer or packet is passed to selectors; no real-world research.'};
}
