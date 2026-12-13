// Reproducible demonstration with hand-authored synthetic evidence and labels.
// Not an evaluation of live Cognitive Lab or a blinded held-out benchmark.
import {emptyCycle,runCycle} from './integrated-cognitive-cycle.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const out=process.argv[2]||'/tmp/cognitive-cycle';
const claim={id:'claim_alpha',subject:'Hypothesis',object:'Proposal'};
const obs=(id,text,origin)=>({id,text,source:'synthetic:'+id,...(origin?{origin:'synthetic:'+origin}:{})});
const inputs=[
 {observations:[]},
 {observations:[obs('mem_a','Hypothesis supports proposal.','origin_a')]},
 {observations:[obs('mem_mirror','Hypothesis supports proposal.','origin_a')]},
 {observations:[obs('mem_b','Hypothesis supports proposal.','origin_b')]},
 {observations:[obs('mem_c','Hypothesis contradicts proposal.','origin_c')]},
 {observations:[obs('mem_d','Hypothesis contradicts proposal.','origin_d')]},
 {observations:[]}
];
const labels=['unassessed','insufficient-independent-evidence','insufficient-independent-evidence','provisionally-supported','contested','contested'];
let state=emptyCycle();const reports=[];
for(let i=0;i<inputs.length;i++){
 const grades=i?[{cycle:i,expected:labels[i-1],source:'synthetic:fixture_grader'}]:[];
 const r=runCycle(state,{claim,...inputs[i],grades});
 state=r.state;reports.push(r.report);
 console.log(JSON.stringify({cycle:state.cycle,assessment:r.report.claim.assessment,evidenceCount:r.report.claim.evidence.length,contradictionCount:r.report.claim.contradictions.length,confidence:r.report.prediction.estimatedReliability,gradedSamples:r.report.prediction.samples,question:r.report.researchQuestion}));
}
const baseline=state.grades.reduce((n,r)=>n+(0.5-Number(r.correct))**2,0)/state.grades.length;
console.log(JSON.stringify({synthetic:true,fixtureOnly:true,cycles:state.cycle,grades:state.grades.length,correct:state.grades.filter(g=>g.correct).length,frozenConfidenceBrier:baseline,onlineConfidenceBrier:reports.at(-1).calibration.brier,frontier:state.frontier,executedQuestions:0}));
mkdirSync(out,{recursive:true});writeFileSync(join(out,'state.json'),JSON.stringify(state,null,2));writeFileSync(join(out,'reports.json'),JSON.stringify(reports,null,2));
