// Matched final-stage responses to disputed identity; no extra requests.
import {runVerification,trainUncertain,trainVerification} from './verification-value-benchmark.mjs';
import {assessProvenance} from './cognitive-provenance-conditional.mjs';
import {makeConditionalEvaluation} from './provenance-conditional-evaluation.mjs';
import {CONDITIONS,perturbProvenance,TRUSTED_WITNESSES} from './provenance-attestation-evaluation.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {assess} from './hybrid-planner-benchmark.mjs';
const MODES=['no-check','raw','withhold','consensus'];
export function finalView(ep,run,mode){
 const view=assessProvenance({claim:ep.claim,initial:ep.initial,initialEvents:ep.initialEvents,history:run.rawHistory,ledger:run.ledger,trustedWitnesses:TRUSTED_WITNESSES},{mode:mode==='no-check'?'raw':mode});
 // No hidden target or truth enters the view. Grade only afterward.
 const g=assess({claim:{assessment:view.assessment,activeMemoryIds:[],excluded:[]}},ep.target,ep.truth);
 return {...run,policy:mode,view,finalCorrect:g.correct,finalFalse:g.falseCommitment,finalUnsupported:g.unsupportedCommitment};
}
export function evaluateConditional(models,episodes=makeConditionalEvaluation()){
 if(!Object.values(models).every(m=>m.frozen))throw Error('Frozen models required');
 const hash=modelHash(models),rows=[];
 for(const [i,original] of episodes.entries())for(const seed0 of [13801,15217,19103])for(const condition of CONDITIONS){
  const seed=seed0+i*101,ep=perturbProvenance(original,condition);
  const actual=new Map([...original.initial,...original.options.flatMap(o=>o.payload?.observations||[])].map(m=>[m.id,m.origin||m.source]));
  const raw=runVerification(ep,'contextual-value',{models,seed}),none=runVerification(ep,'no-check',{models,seed});
  for(const mode of MODES){
   const r=finalView(ep,mode==='no-check'?none:raw,mode),verified=r.ledger.records.filter(x=>x.status==='verified');
   const disputed=r.ledger.records.find(x=>x.status==='disputed');
   rows.push({...r,condition,corrected:verified.filter(x=>condition!=='clean'&&x.reportId===original.forgedId&&x.origin===actual.get(x.reportId)).length,
    falseVerified:verified.filter(x=>x.origin!==actual.get(x.reportId)).length,
    trueOriginCovered:!!disputed&&r.view.worlds.some(w=>w.origin===actual.get(disputed.reportId))});
  }
 }
 if(modelHash(models)!==hash)throw Error('Evaluation mutated model');
 const aggregate=rs=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.policy===mode),sum=k=>r.reduce((s,x)=>s+x[k],0);
  return [mode,{correct:r.filter(x=>x.finalCorrect).length,total:r.length,accuracy:r.filter(x=>x.finalCorrect).length/r.length,
   falseCommitments:r.filter(x=>x.finalFalse).length,unsupportedCommitments:r.filter(x=>x.finalUnsupported).length,
   abstentions:r.filter(x=>x.view.abstained).length,disputed:r.filter(x=>x.view.disputed).length,
   invariant:r.filter(x=>x.view.reason==='invariant-across-conditional-origins').length,
   changed:r.filter(x=>x.view.assessment!==x.view.raw).length,checks:sum('checks'),corrected:sum('corrected'),falseVerified:sum('falseVerified'),
   trueOriginCovered:r.filter(x=>x.trueOriginCovered).length}];
 }));
 const paired={};
 for(const condition of CONDITIONS){
  const rs=rows.filter(x=>x.condition===condition);
  paired[condition]=Object.fromEntries(['withhold','consensus'].map(mode=>{
   const ds=rs.filter(x=>x.policy===mode).map(x=>Number(x.finalCorrect)-Number(rs.find(y=>y.policy==='raw'&&y.episode===x.episode&&y.seed===x.seed).finalCorrect));
   return [mode,{improved:ds.filter(x=>x===1).length,regressed:ds.filter(x=>x===-1).length}];
  }));
 }
 return {protocol:'conditional-provenance-reasoning-v1',synthetic:true,modelHash:hash,evaluationEpisodes:episodes.length,evalRuns:rows.length,
 overall:aggregate(rows),byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),
 paired,rows,caveat:'Identical acquired packets for raw/withhold/consensus; only final assessment changes. Disputed identities are never verified. Explicit provenance-undetermined is scored incorrect against ordinary target, not counted as a decisive claim. One disputed report maximum; source-equality worlds are bounded and assume other acquired identities and audits. No real-world authentication.'};
}
export {trainUncertain,trainVerification};
