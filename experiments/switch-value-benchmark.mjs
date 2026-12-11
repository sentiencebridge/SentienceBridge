// Paired intervention training: execute real simulator continuations, not hypothetical
// outcomes. Prefixes are generated with randomized mixed research strategies.
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {selectLead,assess,summarize} from './hybrid-planner-benchmark.mjs';
import {planResearch} from './cognitive-research-planner.mjs';
import {hybridPlan} from './cognitive-hybrid-planner.mjs';
import {makeAcquisitionEpisodes,shuffle} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeSwitchEvaluation} from './switch-value-evaluation.mjs';
import {POLICIES,chooseStrategy,observableContext} from './cognitive-strategy-self-model.mjs';
import {trainDynamic,runDynamicEpisode} from './dynamic-strategy-benchmark.mjs';
import {CANDIDATES,emptySwitchModel,addSwitchGrade,freezeSwitch,decideSwitch,utility} from './cognitive-switch-value.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const copy=structuredClone;
export function start(ep,seed){
 const {state,report}=runTemporalCycle(emptyTemporalCycle(),{claim:copy(ep.claim),observations:copy(ep.initial),events:copy(ep.initialEvents)});
 return {state,report,remaining:shuffle(ep.options,seed).map(o=>copy(o.descriptor)),previous:null,records:[{request:0,selection:null,payloadCounts:{observations:0,events:0},...assess(report,ep.target,ep.truth)}]};
}
export function advance(ep,s,policy,decision=null){
 const remaining=copy(s.remaining),left=5-s.records.length,request=s.records.length;
 const context=observableContext(remaining,s.state,s.report);
 const plan=['hybrid-one','hybrid-two'].includes(policy)?hybridPlan(copy(remaining),copy(s.state),copy(s.report),left,{horizon:policy==='hybrid-one'?1:2}):
 ['one-step','two-step'].includes(policy)?planResearch(copy(remaining),copy(s.state),copy(s.report),left,{horizon:policy==='one-step'?1:2}):null;
 const id=plan?plan.id:selectLead(policy,copy(remaining),copy(s.state),copy(s.report));
 const index=remaining.findIndex(d=>d.id===id);
 if(index<0)throw Error('Unavailable lead');
 const selection=remaining.splice(index,1)[0],packet=ep.options.find(o=>o.descriptor.id===id).payload;
 const r=runTemporalCycle(s.state,{claim:copy(ep.claim),...copy(packet)});
 const record={request,context,policy,switched:s.previous!==null&&s.previous!==policy,selection,plan,decision,
 payloadCounts:{observations:packet.observations.length,events:packet.events.length},...assess(r.report,ep.target,ep.truth)};
 return {state:r.state,report:r.report,remaining,previous:policy,records:[...s.records,record]};
}
function finish(ep,s,policy){
 let next=s;
 while(next.records.length<5)next=advance(ep,next,policy);
 const final=next.records.at(-1);
 return {outcome:{correct:final.correct,falseCommitment:final.falseCommitment,unsupportedCommitment:final.unsupportedCommitment},
 actions:next.records.slice(s.records.length).map(r=>({policy:r.policy,id:r.selection.id,assessment:r.assessment}))};
}
export function trainSwitches(episodes=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes()]){
 const controls=trainDynamic(episodes),model=emptySwitchModel(),traces=[];
 for(const [i,ep] of episodes.entries())for(const order of [0,1]){
  const seed=1709+i*101+order*701;
  let s=start(ep,seed);
  // Exogenous, reproducible policy schedule independent of grades.
  const schedule=shuffle(CANDIDATES,seed+127);
  for(let j=0;j<3;j++){
   s=advance(ep,s,schedule[j]);
   const context=observableContext(s.remaining,s.state,s.report),remaining=4-j-1,incumbent=s.previous;
   const stay=finish(ep,s,incumbent);
   for(const alternative of CANDIDATES.filter(p=>p!==incumbent)){
    const change=finish(ep,s,alternative),id='train_'+i+'_'+order+'_'+j+'_'+alternative;
    addSwitchGrade(model,{id,context,remaining,incumbent,alternative,stay:stay.outcome,change:change.outcome,grader:'synthetic:external_fixture_grader'});
    traces.push({id,episode:ep.id,seed,prefix:s.records.slice(1).map(r=>({policy:r.policy,id:r.selection.id,assessment:r.assessment})),stay,change});
   }
  }
 }
 return {models:{...controls,switch:freezeSwitch(model)},traces};
}
export function runSwitchEpisode(ep,mode,{models,seed=1}={}){
 if(!['switch-value','zero-cost'].includes(mode))return runDynamicEpisode(ep,mode,{models,seed});
 let s=start(ep,seed);
 for(let j=0;j<4;j++){
  const switches=s.records.filter(r=>r.switched).length,context=observableContext(s.remaining,s.state,s.report);
  const decision=decideSwitch(models.switch,models.static,context,4-j,s.previous,switches,
   mode==='zero-cost'?{cost:0,maxSwitches:1}:{cost:.08,maxSwitches:1});
  s=advance(ep,s,decision.policy,decision);
 }
 const final=s.records.at(-1);
 return {episode:ep.id,family:ep.family,policy:mode,seed,budget:4,records:s.records,firstCorrect:s.records.find(r=>r.correct)?.request??null,
 finalCorrect:final.correct,finalFalse:final.falseCommitment,finalUnsupported:final.unsupportedCommitment,switches:s.records.filter(r=>r.switched).length};
}
export function evaluateSwitches(models,episodes=makeSwitchEvaluation()){
 if(!models.static.frozen||!models.dynamic.frozen||!models.switch.frozen)throw Error('Frozen evaluation required');
 const hash=modelHash(models),modes=[...POLICIES,'static-learned','dynamic','zero-cost','switch-value'],seeds=[3801,5217,9103],rows=[];
 for(const [i,ep] of episodes.entries())for(const seed of seeds)for(const mode of modes)
  rows.push(runSwitchEpisode(ep,mode,{models,seed:seed+i*101}));
 if(modelHash(models)!==hash)throw Error('Evaluation mutated models');
 const aggregate=rs=>Object.fromEntries(modes.map(mode=>{
  const subset=rs.filter(r=>r.policy===mode),n=subset.length;
  return [mode,{...summarize(subset),switches:subset.reduce((s,r)=>s+r.switches,0),switchedRuns:subset.filter(r=>r.switches>0).length,
  meanNetReward:subset.reduce((s,r)=>s+utility({correct:r.finalCorrect,falseCommitment:r.finalFalse,unsupportedCommitment:r.finalUnsupported})-.08*r.switches,0)/n}];
 }));
 const pairs={};
 for(const baseline of ['static-learned','dynamic','zero-cost']){
  const diffs=rows.filter(r=>r.policy==='switch-value').map(r=>{
   const b=rows.find(x=>x.episode===r.episode&&x.seed===r.seed&&x.policy===baseline);
   return Number(r.finalCorrect)-Number(b.finalCorrect);
  });
  pairs[baseline]={improved:diffs.filter(x=>x===1).length,regressed:diffs.filter(x=>x===-1).length};
 }
 return {protocol:'paired-switch-value-v1',synthetic:true,modelHash:hash,trainingGrades:models.switch.grades.length,evaluationEpisodes:episodes.length,
 evalRuns:rows.length,overall:aggregate(rows),byFamily:Object.fromEntries([...new Set(episodes.map(e=>e.family))].map(f=>[f,aggregate(rows.filter(r=>r.family===f))])),
 paired:pairs,rows,caveat:'Paired branches are executed in the synthetic simulator and externally fixture-graded. Alternative switches for the whole remaining suffix, not a fully adaptive policy. Same training scenarios but additional branch rollouts for the new learner. Coarse context, switch cost, margin and cap are predeclared design choices. New synthetic templates do not establish real-world generalization.'};
}
