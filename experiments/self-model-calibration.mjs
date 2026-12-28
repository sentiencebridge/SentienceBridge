// Isolated metacognitive calibration experiment.
// Does not invoke live Cognitive Lab, alter memory, or access private data.
import {makeTasks} from './self-model-benchmark.mjs';
import {baselinePrediction} from './self-model-baseline.mjs';
export function makeCalibrationModel(){
 return {samples:0, correct:0, byCategory:{}};
}
export function observe(model, task, predicted, actual){
 const category=task.type;
 const current=model.byCategory[category]??{samples:0,correct:0};
 const next={samples:current.samples+1,correct:current.correct+Number(predicted===actual)};
 return {samples:model.samples+1,correct:model.correct+Number(predicted===actual),byCategory:{...model.byCategory,[category]:next}};
}
export function predictWithSelfModel(model,task){
 const base=baselinePrediction(task);
 const stats=model.byCategory[task.type];
 // Laplace-smoothed estimated reliability; confidence is a prediction of correctness.
 const confidence=stats?(stats.correct+1)/(stats.samples+2):0.5;
 return {...base,confidence};
}
export function evaluate(tasks,predict){
 return tasks.map(task=>{
   const p=predict(task);
   const correct=p.answer===task.expected;
   return {id:task.id,category:task.type,answer:p.answer,expected:task.expected,confidence:p.confidence,correct,brier:(p.confidence-Number(correct))**2};
 });
}
export function metrics(rows){
 return {count:rows.length,accuracy:rows.filter(x=>x.correct).length/rows.length,brier:rows.reduce((s,x)=>s+x.brier,0)/rows.length};
}
export function runCalibrationStudy(){
 const tasks=makeTasks(),training=tasks.filter(t=>t.group==='baseline'),heldout=tasks.filter(t=>t.group==='evaluation');
 let model=makeCalibrationModel();
 for(const task of training){const p=baselinePrediction(task);model=observe(model,task,p.answer,task.expected);}
 const control=evaluate(heldout,baselinePrediction);
 const treatment=evaluate(heldout,t=>predictWithSelfModel(model,t));
 return {synthetic:true,liveCognitiveLabEvaluated:false,trainingCount:training.length,heldoutCount:heldout.length,control:metrics(control),treatment:metrics(treatment),model,controlPredictions:control,treatmentPredictions:treatment};
}
