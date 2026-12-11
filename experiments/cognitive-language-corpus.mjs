import {makeLearningPacket,languageExamples,verbalize} from './cognitive-language-interface.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
import {makeOutcomeEvaluation} from './assumption-outcome-evaluation.mjs';
import {makeRobustEvaluation,omitWitnesses} from './assumption-robust-evaluation.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {resolvedInput,buildEnvironments,summarizeEnvironments} from './cognitive-assumption-environments.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
export function buildLanguageCorpus(models=trainRobust()){
 const hash=modelHash(models);
 const splits={train:[...makeAssumptionEvaluation(),...makeResolutionEvaluation()],validation:makeOutcomeEvaluation(),test:makeRobustEvaluation().map((ep,i)=>omitWitnesses(ep,'eligible-omission',i))};
 const rows=[],diagnostics=[];
 for(const [split,episodes] of Object.entries(splits))for(const ep of episodes){
  let input=structuredClone(ep.input);
  // Capture initial and post-query experiences. Ground-truth identity is
  // revealed ONLY by the simulated external answer to a selected query.
  for(let stage=0;stage<2;stage++){
   const packet=makeLearningPacket(input,models);
   const table=buildEnvironments(input),view=summarizeEnvironments(table);
   const examples=languageExamples(packet,split,ep.id+'_'+stage);
   rows.push(...examples);
   diagnostics.push({split,episode:ep.id,stage,assessment:packet.assessment,worlds:packet.modeledWorldCount,unresolved:packet.unresolvedIds.length,
    query:packet.nextResearch?.reportId??null,faithful:packet.assessment===view.assessment&&JSON.stringify(packet.conditionalLabels)===JSON.stringify(view.labels),
    exactEvidence:packet.evidence.every(e=>[...input.initial,...input.history.flatMap(p=>p.observations)].some(m=>m.id===e.id&&m.text===e.excerpt)),
    noPrematureVerification:packet.evidence.every(e=>e.identityStatus==='verified'||e.verifiedOrigin===null),
    allAnswersReproducible:examples.every((e,i)=>e.answer===verbalize(packet,e.intent,split==='train'?i%2:split==='validation'?0:1))});
   if(!packet.nextResearch)break;
   const id=packet.nextResearch.reportId;
   input=resolvedInput(input,{[id]:ep.truthOrigins[id]});
  }
 }
 if(hash!==modelHash(models))throw Error('Model mutated');
 const summary=Object.fromEntries(Object.keys(splits).map(split=>{
  const r=rows.filter(x=>x.split===split),d=diagnostics.filter(x=>x.split===split);
  return [split,{episodes:splits[split].length,snapshots:d.length,examples:r.length,assessments:Object.fromEntries([...new Set(d.map(x=>x.assessment))].map(a=>[a,d.filter(x=>x.assessment===a).length])),
   distinctQuestions:new Set(r.map(x=>x.question)).size,distinctAnswers:new Set(r.map(x=>x.answer)).size,faithful:d.filter(x=>x.faithful).length,exactEvidence:d.filter(x=>x.exactEvidence).length,
   noPrematureVerification:d.filter(x=>x.noPrematureVerification).length,allAnswersReproducible:d.filter(x=>x.allAnswersReproducible).length}];
 }));
 return {protocol:'cognitive-language-interface-v1',synthetic:true,modelHash:hash,summary,rows,diagnostics,
  caveat:'Deterministic template-generated language targets from bounded synthetic cognition. Assessment already supplied in context; this tests export fidelity, not neural reasoning. Fixture splits reuse earlier research families, not independent real-world data. No Genesis training or production changes.'};
}
