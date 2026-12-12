// Learn an action override from actual paired simulator continuations.
// One override per evaluation investigation; otherwise use frozen active curiosity.
import {start,advance,trainSwitches} from './switch-value-benchmark.mjs';
import {runAdaptiveEpisode} from './adaptive-threshold-benchmark.mjs';
import {selectLead,assess,summarize} from './hybrid-planner-benchmark.mjs';
import {runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {makeAcquisitionEpisodes,shuffle} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeAdaptiveEvaluation} from './adaptive-threshold-evaluation.mjs';
import {makeActionEvaluation} from './action-value-evaluation.mjs';
import {progressSnapshot,observedProgress} from './cognitive-adaptive-threshold.mjs';
import {actionFeatures,emptyActionModel,recordActionGrade,freezeAction,chooseAction} from './cognitive-action-value.mjs';
import {utility,CANDIDATES} from './cognitive-switch-value.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const copy=structuredClone;
const outcome=r=>({correct:r.correct,falseCommitment:r.falseCommitment,unsupportedCommitment:r.unsupportedCommitment});
export const activeId=s=>selectLead('active',copy(s.remaining),copy(s.state),copy(s.report));
export function advanceLead(ep,s,id,decision=null){
 const remaining=copy(s.remaining),index=remaining.findIndex(d=>d.id===id);
 if(index<0)throw Error('Unavailable lead');
 const selection=remaining.splice(index,1)[0],packet=ep.options.find(o=>o.descriptor.id===id).payload;
 const r=runTemporalCycle(s.state,{claim:copy(ep.claim),...copy(packet)});
 const record={request:s.records.length,selection,decision,policy:'active',switched:false,override:!!decision?.changed,
 payloadCounts:{observations:packet.observations.length,events:packet.events.length},...assess(r.report,ep.target,ep.truth)};
 return {state:r.state,report:r.report,remaining,previous:'active',records:[...s.records,record]};
}
export function finish(ep,s,id){
 let n=advanceLead(ep,s,id);
 while(n.records.length<5)n=advanceLead(ep,n,activeId(n));
 return {outcome:outcome(n.records.at(-1)),actions:n.records.slice(s.records.length).map(r=>r.selection.id)};
}
export function trainActions(episodes=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeAdaptiveEvaluation()]){
 const model=emptyActionModel(),traces=[];
 for(const [i,ep] of episodes.entries()){
  const seed=2309+i*113;let s=start(ep,seed),stagnation=0;
  const schedule=shuffle(CANDIDATES,seed+71);
  for(let j=0;j<4;j++){
   const features=actionFeatures(s.remaining,s.state,s.report,4-j,stagnation),baseId=activeId(s),base=finish(ep,s,baseId);
   for(const d of s.remaining.filter(d=>d.id!==baseId)){
    const alt=finish(ep,s,d.id),id='train_'+i+'_'+j+'_'+d.id;
    recordActionGrade(model,{id,features,baseId,altId:d.id,base:base.outcome,alternative:alt.outcome,grader:'synthetic:external_fixture_grader'});
    traces.push({id,episode:ep.id,seed,prefix:s.records.slice(1).map(r=>r.selection.id),base:base.actions,alternative:alt.actions});
   }
   const before=progressSnapshot(s.state,s.report);
   // Mixed, independently scheduled prefixes; active continuation after intervention.
   s=advance(ep,s,schedule[j]);
   stagnation=observedProgress(before,progressSnapshot(s.state,s.report)).informative?0:stagnation+1;
  }
 }
 return {model:freezeAction(model),traces};
}
export function runActionEpisode(ep,mode,{models,seed=1}={}){
 if(!['action-context','action-pooled'].includes(mode))return runAdaptiveEpisode(ep,mode,{models,seed});
 let s=start(ep,seed),stagnation=0,used=0;
 for(let j=0;j<4;j++){
  const features=actionFeatures(s.remaining,s.state,s.report,4-j,stagnation),baseId=activeId(s);
  const decision=chooseAction(models.action,features,baseId,used,{mode:mode==='action-pooled'?'pooled':'contextual'});
  const before=progressSnapshot(s.state,s.report);
  s=advanceLead(ep,s,decision.id,decision);used+=Number(decision.changed);
  stagnation=observedProgress(before,progressSnapshot(s.state,s.report)).informative?0:stagnation+1;
 }
 const final=s.records.at(-1);
 return {episode:ep.id,family:ep.family,policy:mode,seed,budget:4,records:s.records,firstCorrect:s.records.find(r=>r.correct)?.request??null,
 finalCorrect:final.correct,finalFalse:final.falseCommitment,finalUnsupported:final.unsupportedCommitment,switches:0,overrides:used};
}
export function evaluateActions(models,episodes=makeActionEvaluation()){
 if(!['static','dynamic','switch','action'].every(k=>models[k]?.frozen))throw Error('Frozen models required');
 const hash=modelHash(models),modes=['passive','fixed-priority','active','one-step','two-step','hybrid-one','hybrid-two','static-learned','dynamic','zero-cost','switch-value','low-fixed','uncertainty-only','adaptive','action-pooled','action-context'],seeds=[5801,7217,11103],rows=[];
 for(const [i,ep] of episodes.entries())for(const seed of seeds)for(const mode of modes)rows.push(runActionEpisode(ep,mode,{models,seed:seed+i*101}));
 if(modelHash(models)!==hash)throw Error('Evaluation mutated model');
 const aggregate=rs=>Object.fromEntries(modes.map(mode=>{
  const subset=rs.filter(r=>r.policy===mode),overrides=subset.flatMap(r=>r.records.filter(x=>x.override));
  return [mode,{...summarize(subset),switches:subset.reduce((s,r)=>s+r.switches,0),overrides:overrides.length,
   stagnantOverrides:overrides.filter(r=>r.decision.features.stagnation>0).length,
   meanNetReward:subset.reduce((s,r)=>s+utility({correct:r.finalCorrect,falseCommitment:r.finalFalse,unsupportedCommitment:r.finalUnsupported})-.08*(r.switches+(r.overrides||0)),0)/subset.length}];
 }));
 const paired={};
 for(const baseline of ['active','static-learned','dynamic','adaptive','action-pooled']){
  const ds=rows.filter(r=>r.policy==='action-context').map(r=>Number(r.finalCorrect)-Number(rows.find(x=>x.episode===r.episode&&x.seed===r.seed&&x.policy===baseline).finalCorrect));
  paired[baseline]={improved:ds.filter(x=>x===1).length,regressed:ds.filter(x=>x===-1).length};
 }
 return {protocol:'paired-action-value-v1',synthetic:true,modelHash:hash,trainingGrades:models.action.grades.length,evaluationEpisodes:episodes.length,evalRuns:rows.length,
 overall:aggregate(rows),byFamily:Object.fromEntries([...new Set(episodes.map(e=>e.family))].map(f=>[f,aggregate(rows.filter(r=>r.family===f))])),paired,rows,
 caveat:'One direct action override followed by active curiosity, trained on mixed prefixes. Prior adaptive evaluation is now training only. Older controls use original training. Additional training and intervention type differ; context versus pooled ablation isolates feature conditioning. No real-world generalization.'};
}
export {trainSwitches};
