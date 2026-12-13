// Offline evaluation of explicitly exported, sanitized, externally graded outcomes.
// Does not fetch live data, access Supabase, or modify the autonomous worker.
import {emptySelfModel,addObservation,predictReliability} from './cognitive-self-model.mjs';
const idPattern=/^[a-z][a-z0-9_-]{1,63}$/;
function validate(rows){
 if(!Array.isArray(rows)||rows.length<8)throw new TypeError('Need at least eight graded records');
 const seen=new Set();
 return rows.map(r=>{
  if(!r||!idPattern.test(r.id)||!idPattern.test(r.capability)||typeof r.correct!=='boolean'||seen.has(r.id))throw new TypeError('Invalid or duplicate graded record');
  if(Object.keys(r).some(key=>!['id','capability','correct'].includes(key)))throw new TypeError('Unexpected or sensitive fields');
  seen.add(r.id);
  // Only allow narrow scalar fields: no raw prompts, answers, memory text or secrets.
  return {id:r.id,capability:r.capability,correct:r.correct};
 });
}
export function evaluateGradedOutcomes(input,{trainingCount}={}){
 const rows=validate(input);
 if(!Number.isInteger(trainingCount)||trainingCount<4||trainingCount>rows.length-4)throw new TypeError('Invalid chronological split');
 let model=emptySelfModel();
 for(const r of rows.slice(0,trainingCount))model=addObservation(model,{id:r.id,capability:r.capability,outcome:r.correct?'success':'failure',source:'externally-graded:'+r.id});
 const heldout=rows.slice(trainingCount).map(r=>({
  id:r.id,capability:r.capability,actual:Number(r.correct),
  controlConfidence:0.5,
  treatmentConfidence:predictReliability(model,r.capability).estimatedReliability
 }));
 const brier=field=>heldout.reduce((sum,r)=>sum+(r[field]-r.actual)**2,0)/heldout.length;
 return {liveInferencePerformed:false,requiresExternalGrading:true,trainingCount,heldoutCount:heldout.length,controlBrier:brier('controlConfidence'),treatmentBrier:brier('treatmentConfidence'),heldout,disclaimer:'Results describe the supplied graded records only. No live inference or causal improvement is established.'};
}
