// Compare acquisition-backed reconciliation with frozen uncertainty-aware controls.
// Every policy receives the same four acquired packets maximum. The reconciler
// sees only the packet after it has been selected and acquired.
import {start} from './switch-value-benchmark.mjs';
import {activeId,advanceLead} from './action-value-benchmark.mjs';
import {trainUncertain,runUncertain} from './uncertain-lineage-benchmark.mjs';
import {uncertainFeatures} from './cognitive-uncertain-lineage.mjs';
import {chooseRelational} from './cognitive-relational-action.mjs';
import {emptyLineage,reconcileAcquired,quarantineMenu} from './cognitive-lineage-reconciliation.mjs';
import {progressSnapshot,observedProgress} from './cognitive-adaptive-threshold.mjs';
import {CONDITIONS,perturbDescriptors} from './relational-robustness-fixtures.mjs';
import {makeReconciliationEvaluation} from './lineage-reconciliation-evaluation.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {utility} from './cognitive-switch-value.mjs';
const modes=['active','robust','uncertain','observe-only','local-reconciliation','global-reconciliation'];
export function runReconciliation(ep,mode,{models,seed=1}={}){
 if(!modes.includes(mode))throw Error('Unknown mode');
 if(['active','robust','uncertain'].includes(mode))return runUncertain(ep,mode,{models,seed});
 let s=start(ep,seed),stagnation=0,used=0,ledger=emptyLineage();
 const scope=mode==='local-reconciliation'?'local':mode==='global-reconciliation'?'global':'none';
 for(let j=0;j<4;j++){
  const menu=quarantineMenu(s.remaining,ledger,{scope});
  const baseId=activeId({...s,remaining:menu});
  const features=uncertainFeatures(menu,s.state,s.report,4-j,stagnation);
  const decision=chooseRelational(models.uncertain,features,baseId,used);
  const before=progressSnapshot(s.state,s.report);
  const descriptor=s.remaining.find(d=>d.id===decision.id);
  const next=advanceLead(ep,s,decision.id,decision);
  // At this point the selected packet has been acquired. No other packet is read.
  const packet=ep.options.find(o=>o.descriptor.id===decision.id).payload;
  ledger=reconcileAcquired(ledger,descriptor,packet);
  next.records.at(-1).lineage=ledger.records.at(-1);
  next.records.at(-1).quarantined=menu.filter(d=>d.quarantined).map(d=>d.id);
  s=next;used+=Number(decision.changed);
  stagnation=observedProgress(before,progressSnapshot(s.state,s.report)).informative?0:stagnation+1;
 }
 const f=s.records.at(-1);
 return {episode:ep.id,family:ep.family,policy:mode,seed,budget:4,records:s.records,firstCorrect:s.records.find(r=>r.correct)?.request??null,
 finalCorrect:f.correct,finalFalse:f.falseCommitment,finalUnsupported:f.unsupportedCommitment,switches:0,overrides:used,ledger};
}
export function evaluateReconciliation(models,episodes=makeReconciliationEvaluation()){
 if(!Object.values(models).every(m=>m.frozen))throw Error('Frozen models required');
 const hash=modelHash(models),rows=[];
 for(const [i,ep] of episodes.entries())for(const seed0 of [9801,11217,15103]){
  const seed=seed0+i*101;
  for(const condition of CONDITIONS){
   const e=perturbDescriptors(ep,condition,seed+1729);
   const actualById=new Map(ep.options.map(o=>[o.descriptor.id,o.descriptor.origin]));
   for(const mode of modes){
    const r=runReconciliation(e,mode,{models,seed});
    // The evaluator alone compares original descriptor identities to corrections.
    const changed=e.options.filter(o=>o.descriptor.origin!==actualById.get(o.descriptor.id)).map(o=>o.descriptor.id);
    const acquired=r.records.filter(x=>x.selection&&changed.includes(x.selection.id)).length;
    const corrections=(r.ledger?.records||[]).filter(x=>['mismatch','resolved-missing'].includes(x.status));
    rows.push({...r,policy:mode,condition,changed:changed.length,acquiredCorrupt:acquired,
     verifiedCorrections:corrections.filter(x=>changed.includes(x.id)&&x.corrected===actualById.get(x.id)).length,
     falseCorrections:corrections.filter(x=>!changed.includes(x.id)||x.corrected!==actualById.get(x.id)).length});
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
   quarantinedDecisions:r.flatMap(x=>x.records).filter(x=>x.quarantined?.length).length,
   netReward:r.reduce((s,x)=>s+utility({correct:x.finalCorrect,falseCommitment:x.finalFalse,unsupportedCommitment:x.finalUnsupported})-.08*(x.overrides||0),0)/n}];
 }));
 const paired={};
 for(const condition of CONDITIONS){
  const rs=rows.filter(r=>r.condition===condition);
  paired[condition]=Object.fromEntries(['local-reconciliation','global-reconciliation'].map(m=>{
   const ds=rs.filter(r=>r.policy===m).map(r=>Number(r.finalCorrect)-Number(rs.find(x=>x.episode===r.episode&&x.seed===r.seed&&x.policy==='observe-only').finalCorrect));
   return [m,{improved:ds.filter(x=>x===1).length,regressed:ds.filter(x=>x===-1).length}];
  }));
 }
 return {protocol:'lineage-reconciliation-v1',synthetic:true,modelHash:hash,trainingGrades:Object.fromEntries(Object.entries(models).map(([k,m])=>[k,m.grades.length])),
 evaluationEpisodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),paired,rows,
 caveat:'Payload provenance is trusted within this synthetic simulator. Only acquired source identities can be reconciled; unacquired links are quarantined, not repaired. A descriptor mismatch is not evidence that other descriptors are false. No live source authentication or production changes.'};
}
export {trainUncertain};
