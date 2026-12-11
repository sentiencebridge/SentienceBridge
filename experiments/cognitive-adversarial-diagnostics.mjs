// Adversarial diagnostic cases. These intentionally include known extraction blind spots.
// Expectations are manually specified and are not learned from the pipeline.
import {evaluateEvidence} from './cognitive-integrated-loop.mjs';
import {scoreClaimPredictions} from './cognitive-integrated-evaluation.mjs';
export const diagnosticCases=[
 {id:'negation_01',expected:'unassessed',memories:[['Hypothesis does not support proposal.','a'],['Hypothesis does not support proposal.','b']]},
 {id:'quoted_01',expected:'unassessed',memories:[['A witness said "Hypothesis supports proposal."','a'],['Another witness said "Hypothesis supports proposal."','b']]},
 {id:'different_subject_01',expected:'unassessed',memories:[['Alternative supports proposal.','a'],['Alternative supports proposal.','b']]},
 {id:'modal_01',expected:'unassessed',memories:[['Hypothesis may support proposal.','a'],['Hypothesis can support proposal.','b']]},
 {id:'source_alias_01',expected:'insufficient-independent-evidence',memories:[['Hypothesis supports proposal.','same_article_url_a'],['Hypothesis supports proposal.','same_article_url_b']]},
 {id:'conflicting_sources_01',expected:'contested',memories:[['Hypothesis supports proposal.','a'],['Hypothesis contradicts proposal.','b']]},
 {id:'single_source_01',expected:'insufficient-independent-evidence',memories:[['Hypothesis supports proposal.','a']]},
 {id:'two_sources_01',expected:'provisionally-supported',memories:[['Hypothesis supports proposal.','a'],['Hypothesis supports proposal.','b']]},
 {id:'two_negative_01',expected:'provisionally-rejected',memories:[['Hypothesis contradicts proposal.','a'],['Hypothesis contradicts proposal.','b']]},
 {id:'irrelevant_01',expected:'unassessed',memories:[['Comet supports astronomy.','a'],['Cloud contradicts rainfall.','b']]}
];
export function runAdversarialDiagnostics(cases=diagnosticCases){
 const rows=cases.map(item=>{
  const memories=item.memories.map(([text,source])=>({text,source:'synthetic:'+source,...(source.startsWith('same_article_')?{origin:'synthetic:original_article'}:{})}));
  const result=evaluateEvidence(memories,{claimSubject:'Hypothesis',claimObject:'Proposal'});
  return {id:item.id,expected:item.expected,predicted:result.claim.assessment};
 });
 return scoreClaimPredictions(rows);
}
