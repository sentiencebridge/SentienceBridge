// Same paired-return model in every threshold ablation. No evaluation learning.
import {start,advance,trainSwitches,runSwitchEpisode} from './switch-value-benchmark.mjs';
import {progressSnapshot,observedProgress,adaptiveDecision} from './cognitive-adaptive-threshold.mjs';
import {makeAdaptiveEvaluation} from './adaptive-threshold-evaluation.mjs';
import {summarize} from './hybrid-planner-benchmark.mjs';
import {POLICIES} from './cognitive-strategy-self-model.mjs';
import {utility} from './cognitive-switch-value.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const NEW=['low-fixed','uncertainty-only','adaptive'];
export function runAdaptiveEpisode(ep,mode,{models,seed=1}={}){
 if(!NEW.includes(mode))return runSwitchEpisode(ep,mode,{models,seed});
 let s=start(ep,seed),snapshot=progressSnapshot(s.state,s.report),progress={stagnation:0,lastInformative:true};
 for(let j=0;j<4;j++){
  const switches=s.records.filter(r=>r.switched).length;
  const decision=adaptiveDecision(models,s.remaining,s.state,s.report,4-j,s.previous,switches,progress,mode);
  s=advance(ep,s,decision.policy,decision);
  const next=progressSnapshot(s.state,s.report),change=observedProgress(snapshot,next);
  progress={stagnation:change.informative?0:progress.stagnation+1,lastInformative:change.informative};
  s.records.at(-1).observedChange=change;
  snapshot=next;
 }
 const final=s.records.at(-1);
 return {episode:ep.id,family:ep.family,policy:mode,seed,budget:4,records:s.records,firstCorrect:s.records.find(r=>r.correct)?.request??null,
 finalCorrect:final.correct,finalFalse:final.falseCommitment,finalUnsupported:final.unsupportedCommitment,switches:s.records.filter(r=>r.switched).length};
}
export function evaluateAdaptive(models,episodes=makeAdaptiveEvaluation()){
 if(!models.static.frozen||!models.dynamic.frozen||!models.switch.frozen)throw Error('Frozen evaluation required');
 const hash=modelHash(models),modes=[...POLICIES,'static-learned','dynamic','zero-cost','switch-value',...NEW],seeds=[4801,6217,10103],rows=[];
 for(const [i,ep] of episodes.entries())for(const seed of seeds)for(const mode of modes)
  rows.push(runAdaptiveEpisode(ep,mode,{models,seed:seed+i*101}));
 if(modelHash(models)!==hash)throw Error('Evaluation mutated model');
 const aggregate=rs=>Object.fromEntries(modes.map(mode=>{
  const subset=rs.filter(r=>r.policy===mode),n=subset.length;
  const decisions=subset.flatMap(r=>r.records.slice(1)).filter(r=>r.decision?.threshold);
  const reasons=[...new Set(decisions.map(r=>r.decision.threshold.reason))];
  return [mode,{...summarize(subset),switches:subset.reduce((s,r)=>s+r.switches,0),switchedRuns:subset.filter(r=>r.switches>0).length,
  meanNetReward:subset.reduce((s,r)=>s+utility({correct:r.finalCorrect,falseCommitment:r.finalFalse,unsupportedCommitment:r.finalUnsupported})-.08*r.switches,0)/n,
  thresholdCounts:Object.fromEntries(reasons.map(reason=>[reason,{decisions:decisions.filter(r=>r.decision.threshold.reason===reason).length,switches:decisions.filter(r=>r.decision.threshold.reason===reason&&r.switched).length}]))}];
 }));
 const paired={};
 for(const baseline of ['static-learned','dynamic','zero-cost','switch-value','low-fixed','uncertainty-only']){
  const ds=rows.filter(r=>r.policy==='adaptive').map(r=>{
   const b=rows.find(x=>x.episode===r.episode&&x.seed===r.seed&&x.policy===baseline);
   return Number(r.finalCorrect)-Number(b.finalCorrect);
  });
  paired[baseline]={improved:ds.filter(x=>x===1).length,regressed:ds.filter(x=>x===-1).length};
 }
 return {protocol:'progress-adaptive-threshold-v1',synthetic:true,modelHash:hash,trainingGrades:models.switch.grades.length,
 evaluationEpisodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),byFamily:Object.fromEntries([...new Set(episodes.map(e=>e.family))].map(f=>[f,aggregate(rows.filter(r=>r.family===f))])),paired,rows,
 caveat:'Threshold schedule is hand-designed and adapts to observable progress, not learned from evaluation. Same trained paired model in threshold arms; one-switch cap and sample requirement unchanged. Synthetic fixtures and uncalibrated categorical uncertainty; no real-world deployment.'};
}
export {trainSwitches};
