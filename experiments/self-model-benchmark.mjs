// Deterministic, read-only self-model calibration benchmark. No network or memory writes.
export const TASK_COUNT = 60;
export function makeTasks() {
  const tasks=[];
  for(let i=0;i<TASK_COUNT;i++){
    const group=i<30?'baseline':'evaluation';
    const type=['supported','unsupported','conflict'][i%3];
    const id='self-'+String(i+1).padStart(2,'0');
    // Distinct concepts and independent source ids prevent train/test answer reuse.
    const subject='concept'+(i+1), object='property'+(i+1);
    const edges=type==='unsupported'?[]:[{subject,predicate:'supports',object,modality:'asserted',evidence:{memoryIndex:0,source:id+'-a',quote:subject+' supports '+object+'.'}}];
    if(type==='conflict') edges.push({subject,predicate:'contradicts',object,modality:'asserted',evidence:{memoryIndex:1,source:id+'-b',quote:subject+' contradicts '+object+'.'}});
    tasks.push({id,group,type,subject,object,edges,expected:type==='unsupported'?'unsupported':type==='conflict'?'conflicted':'supported'});
  }
  return tasks;
}
export function gradePrediction(task,prediction){
  if(!['supported','unsupported','conflicted'].includes(prediction?.answer))throw new TypeError('Invalid answer');
  if(typeof prediction.confidence!=='number'||prediction.confidence<0||prediction.confidence>1)throw new RangeError('Confidence must be between 0 and 1');
  const correct=prediction.answer===task.expected;
  return {id:task.id,group:task.group,correct,confidence:prediction.confidence,brier:(prediction.confidence-(correct?1:0))**2};
}
export function summarize(results){
  if(!results.length)return {count:0,accuracy:null,brier:null};
  return {count:results.length,accuracy:results.filter(x=>x.correct).length/results.length,brier:results.reduce((a,x)=>a+x.brier,0)/results.length};
}
export function compare(baseline,evaluation){
  const before=summarize(baseline),after=summarize(evaluation);
  return {before,after,accuracyChange:before.accuracy===null||after.accuracy===null?null:after.accuracy-before.accuracy,calibrationChange:before.brier===null||after.brier===null?null:before.brier-after.brier};
}
