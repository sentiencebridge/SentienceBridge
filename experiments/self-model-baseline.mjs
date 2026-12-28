// Baseline uses the existing evidence graph, without a learned self-model.
// This evaluates a deterministic synthetic fixture; it does not query live Cognitive Lab.
import {makeTasks,gradePrediction,summarize} from './self-model-benchmark.mjs';
import {findEvidencePaths,findContradictions} from './cognitive-evidence-graph.mjs';
export function baselinePrediction(task){
 const paths=findEvidencePaths(task.edges,task.subject,task.object);
 const conflicts=findContradictions(task.edges).some(c=>c.subject===task.subject&&c.object===task.object);
 return {answer:conflicts?'conflicted':paths.length?'supported':'unsupported',confidence:0.8};
}
export function runBaseline(tasks=makeTasks().filter(t=>t.group==='baseline')){
 const results=tasks.map(task=>gradePrediction(task,baselinePrediction(task)));
 return {method:'frozen-evidence-graph-rules',synthetic:true,group:'baseline',metrics:summarize(results),results};
}
if(process.argv[1] && import.meta.url===new URL('file://'+process.argv[1]).href){
 console.log(JSON.stringify(runBaseline(),null,2));
}
