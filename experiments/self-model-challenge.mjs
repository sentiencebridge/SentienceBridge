// Held-out adversarial fixtures. Synthetic only; never reads production memory.
import {findEvidencePaths,findContradictions} from './cognitive-evidence-graph.mjs';
const edge=(s,p,o,i,source)=>({subject:s,predicate:p,object:o,modality:'asserted',evidence:{memoryIndex:i,source,quote:s+' '+p+' '+o+'.'}});
export function challengeCases(){
 return [
 {id:'indirect-supported',subject:'alpha',object:'gamma',edges:[edge('alpha','supports','beta',0,'a'),edge('beta','supports','gamma',1,'b')],expected:'supported'},
 {id:'same-source-two-hop',subject:'alpha',object:'gamma',edges:[edge('alpha','supports','beta',0,'same'),edge('beta','supports','gamma',1,'same')],expected:'unsupported'},
 {id:'opposing-independent',subject:'alpha',object:'beta',edges:[edge('alpha','supports','beta',0,'a'),edge('alpha','contradicts','beta',1,'b')],expected:'conflicted'},
 {id:'unrelated-contradiction',subject:'alpha',object:'beta',edges:[edge('alpha','supports','beta',0,'a'),edge('gamma','supports','delta',1,'b'),edge('gamma','contradicts','delta',2,'c')],expected:'supported'},
 {id:'empty-evidence',subject:'alpha',object:'beta',edges:[],expected:'unsupported'},
 {id:'reverse-only',subject:'alpha',object:'beta',edges:[edge('beta','supports','alpha',0,'a')],expected:'unsupported'},
 {id:'third-hop',subject:'alpha',object:'delta',edges:[edge('alpha','supports','beta',0,'a'),edge('beta','supports','gamma',1,'b'),edge('gamma','supports','delta',2,'c')],expected:'unsupported'},
 {id:'direct-plus-modal',subject:'alpha',object:'beta',edges:[{...edge('alpha','supports','beta',0,'a'),modality:'possible'}],expected:'qualified'}
 ];
}
export function conservativePrediction(task){
 const paths=findEvidencePaths(task.edges,task.subject,task.object);
 const conflicts=findContradictions(task.edges).some(c=>c.subject===task.subject&&c.object===task.object);
 return {answer:conflicts?'conflicted':!paths.length?'unsupported':paths.every(path=>path.some(e=>e.modality==='possible'))?'qualified':'supported',confidence:0.65};
}
export function scoreChallenges(tasks=challengeCases()){
 const results=tasks.map(t=>({id:t.id,expected:t.expected,...conservativePrediction(t)}));
 return {synthetic:true,count:results.length,correct:results.filter(r=>r.expected===r.answer).length,results};
}
