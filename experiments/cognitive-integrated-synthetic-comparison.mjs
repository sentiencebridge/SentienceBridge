// Deterministic synthetic smoke comparison. Not blinded or a live model evaluation.
import {buildEvidenceGraph} from './cognitive-evidence-graph.mjs';
import {evaluateEvidence} from './cognitive-integrated-loop.mjs';
import {compareClaimPredictions} from './cognitive-integrated-evaluation.mjs';
export const syntheticCases=[
 {id:'case_support',expected:'provisionally-supported',memories:[['Hypothesis supports proposal.','a'],['Hypothesis supports proposal.','b']]},
 {id:'case_reject',expected:'provisionally-rejected',memories:[['Hypothesis contradicts proposal.','a'],['Hypothesis contradicts proposal.','b']]},
 {id:'case_conflict',expected:'contested',memories:[['Hypothesis supports proposal.','a'],['Hypothesis contradicts proposal.','b']]},
 {id:'case_single',expected:'insufficient-independent-evidence',memories:[['Hypothesis supports proposal.','a']]},
 {id:'case_repeat',expected:'insufficient-independent-evidence',memories:[['Hypothesis supports proposal.','a'],['Hypothesis supports proposal.','a']]},
 {id:'case_modal',expected:'unassessed',memories:[['Hypothesis may support proposal.','a'],['Hypothesis may support proposal.','b']]},
 {id:'case_empty',expected:'unassessed',memories:[]}
];
export function runSyntheticComparison(cases=syntheticCases){
 const control=[],candidate=[];
 for(const item of cases){
  const memories=item.memories.map(([text,source])=>({text,source:'synthetic:'+source}));
  // Frozen naive control: first asserted claim wins, even with one source.
  const first=buildEvidenceGraph(memories).find(e=>e.subject==='hypothesis'&&e.object==='proposal'&&e.modality==='asserted');
  const controlPrediction=first?(first.predicate==='supports'?'provisionally-supported':'provisionally-rejected'):'unassessed';
  const candidatePrediction=evaluateEvidence(memories,{claimSubject:'Hypothesis',claimObject:'Proposal'}).claim.assessment;
  control.push({id:item.id,expected:item.expected,predicted:controlPrediction});
  candidate.push({id:item.id,expected:item.expected,predicted:candidatePrediction});
 }
 return compareClaimPredictions(control,candidate);
}
