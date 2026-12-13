// Learn the benefit of responding to a mismatch from actual completed branches.
// The prior frozen research learner is identical in every arm.
import {start} from './switch-value-benchmark.mjs';
import {activeId,advanceLead} from './action-value-benchmark.mjs';
import {trainUncertain} from './uncertain-lineage-benchmark.mjs';
import {runReconciliation} from './lineage-reconciliation-benchmark.mjs';
import {uncertainFeatures} from './cognitive-uncertain-lineage.mjs';
import {chooseRelational} from './cognitive-relational-action.mjs';
import {emptyLineage,reconcileAcquired,quarantineMenu} from './cognitive-lineage-reconciliation.mjs';
import {progressSnapshot,observedProgress} from './cognitive-adaptive-threshold.mjs';
import {emptyResponse,observeResponse,freezeResponse,chooseResponse,responseFeatures} from './cognitive-lineage-response.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeAdaptiveEvaluation} from './adaptive-threshold-evaluation.mjs';
import {makeActionEvaluation} from './action-value-evaluation.mjs';
import {makeReconciliationEvaluation} from './lineage-reconciliation-evaluation.mjs';
import {makeResponseEvaluation} from './lineage-response-evaluation.mjs';
import {CONDITIONS,perturbDescriptors} from './relational-robustness-fixtures.mjs';
import {utility} from './cognitive-switch-value.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const modes=['observe-only','local-reconciliation','global-reconciliation','pooled-response','contextual-response'];
const initial=(ep,seed)=>({...start(ep,seed),ledger:emptyLineage(),stagnation:0,used:0});
function step(ep,s,models,scope,response=null){
 const menu=quarantineMenu(s.remaining,s.ledger,{scope}),baseId=activeId({...s,remaining:menu});
 const features=uncertainFeatures(menu,s.state,s.report,5-s.records.length,s.stagnation);
 const decision=chooseRelational(models.uncertain,features,baseId,s.used);
 const before=progressSnapshot(s.state,s.report),descriptor=s.remaining.find(d=>d.id===decision.id);
 const next=advanceLead(ep,s,decision.id,decision);
 const packet=ep.options.find(o=>o.descriptor.id===decision.id).payload;
 const ledger=reconcileAcquired(s.ledger,descriptor,packet);
 next.records.at(-1).lineage=ledger.records.at(-1);
 next.records.at(-1).quarantined=menu.filter(d=>d.quarantined).map(d=>d.id);
 next.records.at(-1).response=response;
 return {...next,ledger,used:s.used+Number(decision.changed),
 stagnation:observedProgress(before,progressSnapshot(next.state,next.report)).informative?0:s.stagnation+1};
}
const mismatch=s=>s.ledger.records.some(r=>r.status==='mismatch');
const reward=s=>{const f=s.records.at(-1);return utility({correct:f.correct,falseCommitment:f.falseCommitment,unsupportedCommitment:f.unsupportedCommitment})-.08*s.used;};
function suffix(ep,s,models,scope){
 let n=structuredClone(s);
 while(n.records.length<5)n=step(ep,n,models,scope);
 return {reward:reward(n),correct:n.records.at(-1).correct,actions:n.records.slice(s.records.length).map(r=>r.selection.id),overrides:n.used};
}
const training=()=>[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeAdaptiveEvaluation(),...makeActionEvaluation(),...makeReconciliationEvaluation()];
export function trainResponses(models,episodes=training()){
 const model=emptyResponse(),traces=[];let opportunities=0;
 for(const [i,original] of episodes.entries())for(const seed0 of [4319,6329]){
  const seed=seed0+i*113,ep=perturbDescriptors(original,'mislinked',seed+1729);
  let s=initial(ep,seed);
  while(s.records.length<5&&!mismatch(s))s=step(ep,s,models,'none');
  if(!mismatch(s)||s.records.length===5)continue;
  opportunities++;
  const features=responseFeatures(s),base=suffix(ep,s,models,'none');
  for(const scope of ['local','global']){
   const alt=suffix(ep,s,models,scope),id='train_'+i+'_'+seed0+'_'+scope;
   observeResponse(model,{id,features,scope,delta:alt.reward-base.reward,grader:'synthetic:external_fixture_grader'});
   traces.push({id,episode:original.id,seed,prefix:s.records.slice(1).map(r=>r.selection.id),features,scope,base,alternative:alt});
  }
 }
 return {model:freezeResponse(model),traces,opportunities};
}
export function runResponse(ep,mode,{models,seed=1}={}){
 if(!['pooled-response','contextual-response'].includes(mode))return runReconciliation(ep,mode,{models,seed});
 let s=initial(ep,seed),response=null,scope='none';
 while(s.records.length<5){
  if(!response&&mismatch(s)){
   response=chooseResponse(models.response,responseFeatures(s),{pooled:mode==='pooled-response'});
   scope=response.scope;
  }
  s=step(ep,s,models,scope,response);
 }
 const f=s.records.at(-1);
 return {episode:ep.id,family:ep.family,policy:mode,seed,budget:4,records:s.records,firstCorrect:s.records.find(r=>r.correct)?.request??null,
 finalCorrect:f.correct,finalFalse:f.falseCommitment,finalUnsupported:f.unsupportedCommitment,switches:0,overrides:s.used,ledger:s.ledger,response};
}
export function evaluateResponses(models,episodes=makeResponseEvaluation()){
 if(!Object.values(models).every(m=>m.frozen))throw Error('Frozen models required');
 const hash=modelHash(models),rows=[];
 for(const [i,ep] of episodes.entries())for(const seed0 of [10801,12217,16103]){
  const seed=seed0+i*101;
  for(const condition of CONDITIONS){
   const e=perturbDescriptors(ep,condition,seed+1729),actual=new Map(ep.options.map(o=>[o.descriptor.id,o.descriptor.origin]));
   for(const mode of modes){
    const r=runResponse(e,mode,{models,seed});
    const changed=e.options.filter(o=>o.descriptor.origin!==actual.get(o.descriptor.id)).map(o=>o.descriptor.id);
    const corrections=r.ledger.records.filter(x=>['mismatch','resolved-missing'].includes(x.status));
    rows.push({...r,policy:mode,condition,acquiredCorrupt:r.records.filter(x=>x.selection&&changed.includes(x.selection.id)).length,
     verifiedCorrections:corrections.filter(x=>changed.includes(x.id)&&x.corrected===actual.get(x.id)).length,
     falseCorrections:corrections.filter(x=>!changed.includes(x.id)||x.corrected!==actual.get(x.id)).length});
   }
  }
 }
 if(modelHash(models)!==hash)throw Error('Evaluation mutated models');
 const aggregate=rs=>Object.fromEntries(modes.map(p=>{
  const r=rs.filter(x=>x.policy===p),n=r.length;
  return [p,{correct:r.filter(x=>x.finalCorrect).length,total:n,accuracy:r.filter(x=>x.finalCorrect).length/n,
   falseCommitments:r.filter(x=>x.finalFalse).length,unsupportedCommitments:r.filter(x=>x.finalUnsupported).length,
   overrides:r.reduce((s,x)=>s+(x.overrides||0),0),acquiredCorrupt:r.reduce((s,x)=>s+x.acquiredCorrupt,0),
   verifiedCorrections:r.reduce((s,x)=>s+x.verifiedCorrections,0),falseCorrections:r.reduce((s,x)=>s+x.falseCorrections,0),
   responseChoices:Object.fromEntries(['none','local','global'].map(scope=>[scope,r.filter(x=>x.response?.scope===scope).length])),
   quarantinedDecisions:r.flatMap(x=>x.records).filter(x=>x.quarantined?.length).length,
   netReward:r.reduce((s,x)=>s+utility({correct:x.finalCorrect,falseCommitment:x.finalFalse,unsupportedCommitment:x.finalUnsupported})-.08*(x.overrides||0),0)/n}];
 }));
 const paired={};
 for(const condition of CONDITIONS){
  const rs=rows.filter(r=>r.condition===condition);
  paired[condition]=Object.fromEntries(modes.filter(m=>m!=='contextual-response').map(m=>{
   const ds=rs.filter(r=>r.policy==='contextual-response').map(r=>Number(r.finalCorrect)-Number(rs.find(x=>x.episode===r.episode&&x.seed===r.seed&&x.policy===m).finalCorrect));
   return [m,{improved:ds.filter(x=>x===1).length,regressed:ds.filter(x=>x===-1).length}];
  }));
 }
 return {protocol:'learned-lineage-response-v1',synthetic:true,modelHash:hash,trainingGrades:models.response.grades.length,
 evaluationEpisodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),paired,rows,
 caveat:'Acquired provenance is trusted in the synthetic environment. Response scope is selected once at first observed mismatch. Learned response values are paired suffix rewards, not probabilities of truth. Original reconciliation suite is training-only. No real-world authentication.'};
}
export {trainUncertain};
