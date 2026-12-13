// Shadow-only adapter for real evidence graph outputs and externally graded feedback.
// Never writes to live memory, auth, Supabase, or the autonomous worker.
import {findEvidencePaths,findContradictions} from './cognitive-evidence-graph.mjs';
import {emptySelfModel,addObservation,predictReliability} from './cognitive-self-model.mjs';
export function shadowPredict({edges,start,end},model=emptySelfModel()){
 if(!Array.isArray(edges)||typeof start!=='string'||typeof end!=='string')throw new TypeError('Invalid evidence task');
 const paths=findEvidencePaths(edges,start,end);
 const conflicts=findContradictions(edges).some(x=>x.subject===start.trim().toLowerCase()&&x.object===end.trim().toLowerCase());
 const answer=conflicts?'conflicted':paths.length?'evidence-path':'no-evidence-path';
 const reliability=predictReliability(model,'evidence');
 return {answer,confidence:reliability.estimatedReliability,samples:reliability.samples,readOnly:true,provenance:{pathCount:paths.length,conflictFlag:conflicts},caveat:'Evidence paths do not establish truth; no live AI inference occurred.'};
}
export function applyGradedFeedback(model,{id,prediction,expected,source}){
 if(!['conflicted','evidence-path','no-evidence-path'].includes(expected)||!['conflicted','evidence-path','no-evidence-path'].includes(prediction?.answer))throw new TypeError('Invalid graded feedback');
 return addObservation(model,{id,capability:'evidence',outcome:prediction.answer===expected?'success':'failure',source});
}
export function runShadowTrial(tasks,splitIndex){
 if(!Array.isArray(tasks)||!Number.isInteger(splitIndex)||splitIndex<1||splitIndex>=tasks.length)throw new TypeError('Invalid split');
 let model=emptySelfModel();
 for(const t of tasks.slice(0,splitIndex)){
  const p=shadowPredict(t);
  model=applyGradedFeedback(model,{id:t.id,prediction:p,expected:t.expected,source:'synthetic:'+t.id});
 }
 const heldout=tasks.slice(splitIndex).map(t=>{
  const control=shadowPredict(t),treatment=shadowPredict(t,model);
  const actual=Number(control.answer===t.expected);
  return {id:t.id,control:control.confidence,treatment:treatment.confidence,actual,answer:control.answer};
 });
 const brier=key=>heldout.reduce((sum,r)=>sum+(r[key]-r.actual)**2,0)/heldout.length;
 return {synthetic:true,liveCognitiveLabEvaluated:false,trainingCount:splitIndex,heldoutCount:heldout.length,controlBrier:brier('control'),treatmentBrier:brier('treatment'),heldout};
}
