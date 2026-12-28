// Controlled comparison using deterministic synthetic outcomes.
// This does not execute Cognitive Lab or access its private memory.
import {emptySelfModel,addObservation,predictReliability} from './cognitive-self-model.mjs';
export function runSelfModelEvaluation(){
 const capabilities=['evidence','contradiction','unknown'];
 const training=Array.from({length:30},(_,i)=>({id:'train_'+String(i+1).padStart(2,'0'),capability:capabilities[i%3],outcome:i%3===0?'success':i%3===1?(i%6===1?'success':'failure'):'failure',source:'synthetic:train:'+i}));
 const evaluation=Array.from({length:30},(_,i)=>({id:'holdout_'+String(i+1).padStart(2,'0'),capability:capabilities[i%3],outcome:i%3===0?'success':i%3===1?(i%6===1?'success':'failure'):'failure'}));
 let model=emptySelfModel();
 for(const observation of training)model=addObservation(model,observation);
 const control=evaluation.map(t=>({id:t.id,capability:t.capability,probability:0.5,actual:Number(t.outcome==='success')}));
 const treatment=evaluation.map(t=>({id:t.id,capability:t.capability,probability:predictReliability(model,t.capability).estimatedReliability,actual:Number(t.outcome==='success')}));
 const score=rows=>({count:rows.length,brier:rows.reduce((sum,r)=>sum+(r.probability-r.actual)**2,0)/rows.length,meanConfidence:rows.reduce((sum,r)=>sum+r.probability,0)/rows.length});
 return {synthetic:true,liveCognitiveLabEvaluated:false,trainingCount:training.length,heldoutCount:evaluation.length,control:score(control),treatment:score(treatment),controlPredictions:control,treatmentPredictions:treatment,modelRevisions:model.revisionHistory.length,limitations:'Repeated deterministic categories, not a blind or independent demonstration of metacognition.'};
}
