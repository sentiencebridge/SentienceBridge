// Matched-data comparison: same executed branches train coarse and relational models.
// Offline oracle is an evaluator-only diagnostic, never a selectable policy.
import {start,trainSwitches} from './switch-value-benchmark.mjs';
import {activeId,advanceLead,finish,trainActions,runActionEpisode} from './action-value-benchmark.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeAdaptiveEvaluation} from './adaptive-threshold-evaluation.mjs';
import {makeActionEvaluation} from './action-value-evaluation.mjs';
import {makeRelationalEvaluation} from './relational-action-evaluation.mjs';
import {progressSnapshot,observedProgress} from './cognitive-adaptive-threshold.mjs';
import {emptyActionModel,recordActionGrade,freezeAction,chooseAction,actionFeatures} from './cognitive-action-value.mjs';
import {emptyRelational,observeRelational,freezeRelational,chooseRelational,relationalFeatures} from './cognitive-relational-action.mjs';
import {summarize} from './hybrid-planner-benchmark.mjs';
import {utility} from './cognitive-switch-value.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const NEW=['matched-coarse','coarse-gated','relational'];
export function trainRelational(episodes=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeAdaptiveEvaluation(),...makeActionEvaluation()]){
 const coarse=emptyActionModel(),rel=emptyRelational(),traces=[];
 for(const [i,ep] of episodes.entries()){
  const seed=3309+i*113;let s=start(ep,seed),stagnation=0;
  for(let j=0;j<4;j++){
   const features=relationalFeatures(s.remaining,s.state,s.report,4-j,stagnation),baseId=activeId(s),base=finish(ep,s,baseId);
   for(const d of s.remaining.filter(d=>d.id!==baseId)){
    const alt=finish(ep,s,d.id),id='train_'+i+'_'+j+'_'+d.id;
    const grade={id,features,baseId,altId:d.id,base:base.outcome,alternative:alt.outcome,grader:'synthetic:external_fixture_grader'};
    observeRelational(rel,grade);
    recordActionGrade(coarse,{...grade,features:actionFeatures(s.remaining,s.state,s.report,4-j,stagnation)});
    traces.push({id,episode:ep.id,seed,prefix:s.records.slice(1).map(r=>r.selection.id),base:base.actions,alternative:alt.actions,baseOutcome:base.outcome,altOutcome:alt.outcome});
   }
   const before=progressSnapshot(s.state,s.report);
   s=advanceLead(ep,s,baseId);
   stagnation=observedProgress(before,progressSnapshot(s.state,s.report)).informative?0:stagnation+1;
  }
 }
 return {coarse:freezeAction(coarse),relational:freezeRelational(rel),traces};
}
export function runRelational(ep,mode,{models,seed=1}={}){
 if(!NEW.includes(mode))return runActionEpisode(ep,mode,{models,seed});
 let s=start(ep,seed),stagnation=0,used=0;
 for(let j=0;j<4;j++){
  const baseId=activeId(s),features=relationalFeatures(s.remaining,s.state,s.report,4-j,stagnation);
  const decision=mode==='matched-coarse'?chooseAction(models.coarse,actionFeatures(s.remaining,s.state,s.report,4-j,stagnation),baseId,used):
    chooseRelational(models.relational,features,baseId,used,{mode});
  const before=progressSnapshot(s.state,s.report);s=advanceLead(ep,s,decision.id,decision);used+=Number(decision.changed);
  stagnation=observedProgress(before,progressSnapshot(s.state,s.report)).informative?0:stagnation+1;
 }
 const f=s.records.at(-1);
 return {episode:ep.id,family:ep.family,policy:mode,seed,budget:4,records:s.records,firstCorrect:s.records.find(r=>r.correct)?.request??null,
 finalCorrect:f.correct,finalFalse:f.falseCommitment,finalUnsupported:f.unsupportedCommitment,switches:0,overrides:used};
}
export function oracleDiagnostic(ep,seed){
 let s=start(ep,seed),best=null;
 const base=finish(ep,s,activeId(s));
 // Oracle enumerates a single override at each active-prefix position. It is
 // diagnostic only; neither its rewards nor selected IDs enter any model.
 let bestCorrect=base.outcome.correct;
 for(let j=0;j<4;j++){
  const baseId=activeId(s);
  for(const d of s.remaining.filter(d=>d.id!==baseId)){
   const alt=finish(ep,s,d.id);
   bestCorrect||=alt.outcome.correct;
   const gain=utility(alt.outcome)-utility(base.outcome);
   if(!best||gain>best.gain)best={request:j+1,id:d.id,gain};
  }
  s=advanceLead(ep,s,baseId);
 }
 return {episode:ep.id,seed,baseCorrect:base.outcome.correct,anyCorrect:bestCorrect,bestGain:best?.gain??0,best};
}
export function evaluateRelational(models,episodes=makeRelationalEvaluation()){
 if(!['static','dynamic','switch','action','coarse','relational'].every(k=>models[k]?.frozen))throw Error('Frozen models required');
 const hash=modelHash(models),modes=['active','one-step','two-step','hybrid-two','static-learned','dynamic','adaptive','action-context',...NEW],rows=[],oracle=[];
 for(const [i,ep] of episodes.entries())for(const seed0 of [6801,8217,12103]){
  const seed=seed0+i*101;
  for(const mode of modes)rows.push(runRelational(ep,mode,{models,seed}));
  oracle.push(oracleDiagnostic(ep,seed));
 }
 if(modelHash(models)!==hash)throw Error('Evaluation mutated model');
 const aggregate=rs=>Object.fromEntries(modes.map(mode=>{
  const subset=rs.filter(r=>r.policy===mode),ov=subset.flatMap(r=>r.records.filter(x=>x.override));
  return [mode,{...summarize(subset),switches:subset.reduce((s,r)=>s+r.switches,0),overrides:ov.length,
  stagnantOverrides:ov.filter(r=>r.decision.features.stagnation>0).length,meanNetReward:subset.reduce((s,r)=>s+utility({correct:r.finalCorrect,falseCommitment:r.finalFalse,unsupportedCommitment:r.finalUnsupported})-.08*(r.switches+(r.overrides||0)),0)/subset.length}];
 }));
 const paired={};
 for(const baseline of ['active','action-context','matched-coarse','coarse-gated','static-learned','dynamic']){
  const ds=rows.filter(r=>r.policy==='relational').map(r=>Number(r.finalCorrect)-Number(rows.find(x=>x.episode===r.episode&&x.seed===r.seed&&x.policy===baseline).finalCorrect));
  paired[baseline]={improved:ds.filter(x=>x===1).length,regressed:ds.filter(x=>x===-1).length};
 }
 return {protocol:'relational-action-v1',synthetic:true,modelHash:hash,trainingGrades:models.relational.grades.length,evaluationEpisodes:episodes.length,evalRuns:rows.length,
 overall:aggregate(rows),byFamily:Object.fromEntries([...new Set(episodes.map(e=>e.family))].map(f=>[f,aggregate(rows.filter(r=>r.family===f))])),paired,
 oracleSummary:{runs:oracle.length,activeCorrect:oracle.filter(x=>x.baseCorrect).length,anySingleOverrideCorrect:oracle.filter(x=>x.anyCorrect).length,positiveGain:oracle.filter(x=>x.bestGain>0).length},
 rows,oracle,caveat:'Oracle is evaluator-only, not achievable policy accuracy. Old controls retain old training. Matched coarse and relational train on identical active prefixes and branches, with the gated ablation isolating relational distinctions. Hand-designed eligibility and thresholds; synthetic scenarios, not independent real-world evidence.'};
}
export {trainSwitches,trainActions};
