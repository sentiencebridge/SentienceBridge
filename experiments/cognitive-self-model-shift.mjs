// Distribution-shift stress test. Synthetic outcomes only; no live inference.
import {emptySelfModel,addObservation,predictReliability} from './cognitive-self-model.mjs';
const score=rows=>({count:rows.length,brier:rows.reduce((s,r)=>s+(r.p-r.actual)**2,0)/rows.length,accuracyAtHalf:rows.filter(r=>(r.p>=0.5)===Boolean(r.actual)).length/rows.length});
export function runShiftStudy(){
 let model=emptySelfModel();
 for(let i=0;i<20;i++)model=addObservation(model,{id:'train_'+i,capability:'evidence',outcome:i<18?'success':'failure',source:'synthetic:'+i});
 // Deliberately reverse the outcome frequency to test overconfidence under shift.
 const shifted=Array.from({length:20},(_,i)=>({id:'shift_'+i,actual:Number(i<2)}));
 const learned=predictReliability(model,'evidence').estimatedReliability;
 const control=shifted.map(t=>({...t,p:0.5}));
 const treatment=shifted.map(t=>({...t,p:learned}));
 return {synthetic:true,liveCognitiveLabEvaluated:false,trainingSuccessRate:18/20,shiftedSuccessRate:2/20,learnedConfidence:learned,control:score(control),treatment:score(treatment),warning:'Demonstrates failure under deliberate distribution shift; not a live Cognitive Lab result.'};
}
