// Matched evidence and frozen decision rule, sequential retrospective grading.
import {emptyCycle,runCycle} from './integrated-cognitive-cycle.mjs';
import {evaluateEvidence} from './cognitive-integrated-loop.mjs';
import {makeEpisodes,FAMILIES} from './integrated-cycle-benchmark-fixtures.mjs';
const U='unassessed',I='insufficient-independent-evidence',S='provisionally-supported',R='provisionally-rejected';
const copy=structuredClone;
const decisive=x=>x===S||x===R;
export function frozenControl(memory,claim){
 const r=evaluateEvidence(memory,{claimSubject:claim.subject,claimObject:claim.object});
 return {assessment:r.claim.assessment,confidence:0.5,question:null};
}
function grade(pred,expected,truth){
 const correct=pred.assessment===expected;
 const known=truth!==null,answered=decisive(pred.assessment);
 const directionCorrect=known&&answered&&((pred.assessment===S)===truth);
 return {...pred,expected,truth,correct,brier:(pred.confidence-Number(correct))**2,
  decisive:answered,knownTruth:known,truthCorrect:directionCorrect,
  falseCommitment:known&&answered&&!directionCorrect,
  unsupportedCommitment:answered&&!decisive(expected),
  appropriateAbstention:!answered&&!decisive(expected)};
}
export function metrics(rows){
 const n=rows.length, count=fn=>rows.filter(fn).length;
 const known=count(r=>r.knownTruth),dec=count(r=>r.knownTruth&&r.decisive);
 return {n,correct:count(r=>r.correct),accuracy:count(r=>r.correct)/n,
  brier:rows.reduce((sum,r)=>sum+r.brier,0)/n,
  decisiveKnown:dec,knownTruth:known,correctDecisive:count(r=>r.truthCorrect),
  decisiveTruthAccuracy:dec?count(r=>r.truthCorrect)/dec:null,
  falseCommitments:count(r=>r.falseCommitment),unsupportedCommitments:count(r=>r.unsupportedCommitment),
  appropriateAbstentions:count(r=>r.appropriateAbstention),questions:count(r=>!!r.question),
  gapQuestions:count(r=>!!r.question&&(r.expected===U||r.expected===I)),
  conflictQuestions:count(r=>!!r.question&&r.expected==='contested')};
}
export function runBenchmark(episodes=makeEpisodes()){
 const records=[];
 for(const episode of episodes){
  let state=emptyCycle(),controlMemory=[];
  for(let i=0;i<episode.steps.length;i++){
   const step=episode.steps[i];
   // Only previous label may be supplied to the integrated self-model.
   // Neither arm sees current expected assessment, current truth or family.
   const grades=i?[{cycle:i,expected:episode.steps[i-1].expected,source:'synthetic:fixture_grader'}]:[];
   const input={claim:copy(episode.claim),observations:copy(step.observations),grades};
   const result=runCycle(state,input);state=result.state;
   controlMemory=controlMemory.concat(copy(step.observations));
   const control=frozenControl(controlMemory,copy(episode.claim));
   const integrated={assessment:result.report.claim.assessment,confidence:result.report.prediction.estimatedReliability,
    question:result.report.researchQuestion,priorGrades:result.report.prediction.samples};
   records.push({episode:episode.id,family:episode.family,cycle:i+1,
    evidenceCount:controlMemory.length,observationIds:step.observations.map(m=>m.id),
    integrated:grade(integrated,step.expected,step.truth),control:grade(control,step.expected,step.truth)});
  }
 }
 const summarize=rows=>({integrated:metrics(rows.map(r=>r.integrated)),control:metrics(rows.map(r=>r.control))});
 return {protocol:'matched-cumulative-evidence-v1',synthetic:true,episodes:episodes.length,cycles:records.length,
  overall:summarize(records),byFamily:Object.fromEntries(FAMILIES.filter(f=>records.some(r=>r.family===f)).map(f=>[f,summarize(records.filter(r=>r.family===f))])),
  byCycle:Object.fromEntries([...new Set(records.map(r=>r.cycle))].map(c=>[c,summarize(records.filter(r=>r.cycle===c))])),
  decisionDisagreements:records.filter(r=>r.integrated.assessment!==r.control.assessment).length,
  records,caveat:'Same deterministic evidence rule and cumulative input in both arms. Only retrospective confidence adaptation and research proposals differ. No evidence acquisition, source authentication, or real-world generalization tested. Hidden reliability and time changes deliberately exceed current architecture.'};
}
