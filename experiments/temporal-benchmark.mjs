// Compare four policies with identical raw observations and external event records.
// The frozen architecture ignores the extra metadata; temporal and reliability
// ablations isolate the effects of each mechanism. No current labels reach inference.
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {runBenchmark,metrics} from './integrated-cycle-benchmark.mjs';
import {makeTemporalEpisodes} from './temporal-benchmark-fixtures.mjs';
const policies={unchanged:{temporal:false,reliability:false},temporal:{temporal:true,reliability:false},reliability:{temporal:false,reliability:true},combined:{temporal:true,reliability:true}};
const S='provisionally-supported',R='provisionally-rejected';
const decisive=x=>x===S||x===R;
function grade(pred,expected,truth){
 const correct=pred.assessment===expected,known=truth!==null,answered=decisive(pred.assessment);
 const directionCorrect=known&&answered&&((pred.assessment===S)===truth);
 return {...pred,expected,truth,correct,brier:(pred.confidence-Number(correct))**2,decisive:answered,knownTruth:known,
 truthCorrect:directionCorrect,falseCommitment:known&&answered&&!directionCorrect,unsupportedCommitment:answered&&!decisive(expected),
 appropriateAbstention:!answered&&!decisive(expected)};
}
export function runTemporalBenchmark(episodes=makeTemporalEpisodes()){
 const baseline=runBenchmark(episodes),records=[];
 for(const ep of episodes){
  const states=Object.fromEntries(Object.keys(policies).map(k=>[k,emptyTemporalCycle()]));
  for(let i=0;i<ep.steps.length;i++){
   const step=ep.steps[i],results={};
   for(const [tag,policy] of Object.entries(policies)){
    const grades=i?[{cycle:i,expected:ep.steps[i-1].expected,source:'synthetic:fixture_grader'}]:[];
    const r=runTemporalCycle(states[tag],{claim:structuredClone(ep.claim),observations:structuredClone(step.observations),events:structuredClone(step.events),grades},policy);
    states[tag]=r.state;
    const c=r.report.claim;
    results[tag]=grade({assessment:c.assessment,confidence:r.report.prediction.estimatedReliability,question:r.report.researchQuestion,
      active:c.activeMemoryIds,excluded:c.excluded,sourceEstimates:c.sourceEstimates},step.expected,step.truth);
   }
   const original=baseline.records.find(r=>r.episode===ep.id&&r.cycle===i+1);
   if(results.unchanged.assessment!==original.integrated.assessment||results.unchanged.confidence!==original.integrated.confidence)throw Error('V1 regression mismatch');
   records.push({episode:ep.id,family:ep.family,availability:ep.availability,cycle:i+1,events:step.events,results});
  }
 }
 const summarize=rows=>Object.fromEntries(Object.keys(policies).map(k=>[k,metrics(rows.map(r=>r.results[k]))]));
 return {protocol:'temporal-source-audit-v2',synthetic:true,episodes:episodes.length,cycles:records.length,
  overall:summarize(records),byFamily:Object.fromEntries([...new Set(records.map(r=>r.family))].map(f=>[f,summarize(records.filter(r=>r.family===f))])),
  byAvailability:Object.fromEntries(['immediate','delayed','missing'].map(a=>[a,summarize(records.filter(r=>r.availability===a))])),
  records,caveat:'Reused V1 synthetic fixtures with externally supplied historical audits and lifecycle signals. Both policies see same inputs but unchanged rule ignores metadata. No independently authenticated sources or novel-world inference established. Missing and delayed signals expose limitations.'};
}
