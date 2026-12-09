// Synthetic integration contract: graph evidence -> belief revision -> graded self-model.
// No Supabase, owner messages, worker actions, or production writes.
import test from 'node:test';
import assert from 'node:assert/strict';
import {buildEvidenceGraph,findContradictions} from './cognitive-evidence-graph.mjs';
import {emptyBeliefs,reviseBelief} from './cognitive-belief-revision.mjs';
import {emptySelfModel,addObservation,predictReliability} from './cognitive-self-model.mjs';

test('independent evidence changes a provisional belief to contested; graded outcomes update self-model',()=>{
 const memories=[
  {text:'Hypothesis supports proposal.',source:'synthetic:source_a'},
  {text:'Hypothesis supports proposal.',source:'synthetic:source_b'},
  {text:'Hypothesis contradicts proposal.',source:'synthetic:source_c'}
 ];
 const edges=buildEvidenceGraph(memories);
 assert.equal(edges.length,3);
 assert.equal(findContradictions(edges).length,2);
 let beliefs=emptyBeliefs();
 const states=[];
 for(const [i,edge] of edges.entries()){
  assert.equal(edge.subject,'hypothesis');
  assert.equal(edge.object,'proposal');
  assert.ok(['supports','contradicts'].includes(edge.predicate));
  assert.equal(edge.modality,'asserted');
  beliefs=reviseBelief(beliefs,{claimId:'hypothesis_proposal',evidenceId:`evidence_${i}`,source:edge.evidence.source,stance:edge.predicate});
  states.push(beliefs.claims.hypothesis_proposal.assessment);
 }
 assert.deepEqual(states,['insufficient-independent-evidence','provisionally-supported','contested']);
 assert.equal(beliefs.history.length,3);
 assert.equal(beliefs.claims.hypothesis_proposal.evidence.length,3);
 // Ground truth must come from an external grader, never inferred from belief status.
 let model=emptySelfModel();
 model=addObservation(model,{id:'graded_trial_a',capability:'evidence_revision',outcome:'success',source:'synthetic:external_grader_a'});
 model=addObservation(model,{id:'graded_trial_b',capability:'evidence_revision',outcome:'failure',source:'synthetic:external_grader_b'});
 assert.equal(predictReliability(model,'evidence_revision').estimatedReliability,0.5);
 assert.equal(model.revisionHistory.length,2);
 assert.equal(predictReliability(emptySelfModel(),'evidence_revision').assessment,'unknown');
});
test('repeated evidence from one source cannot manufacture independent corroboration',()=>{
 const edges=buildEvidenceGraph([
  {text:'Hypothesis supports proposal.',source:'synthetic:source_a'},
  {text:'Hypothesis supports proposal.',source:'synthetic:source_a'}
 ]);
 assert.equal(edges.length,1);
 let beliefs=emptyBeliefs();
 for(const [i,edge] of edges.entries()) beliefs=reviseBelief(beliefs,{claimId:'hypothesis_proposal',evidenceId:`evidence_${i}`,source:edge.evidence.source,stance:edge.predicate});
 assert.equal(beliefs.claims.hypothesis_proposal.assessment,'insufficient-independent-evidence');
});

import {evaluateEvidence} from './cognitive-integrated-loop.mjs';
test('reusable pipeline produces traceable contested assessment and separately graded reliability',()=>{
 const result=evaluateEvidence([
  {text:'Hypothesis supports proposal.',source:'synthetic:a'},
  {text:'Hypothesis supports proposal.',source:'synthetic:b'},
  {text:'Hypothesis contradicts proposal.',source:'synthetic:c'}
 ],{claimSubject:'Hypothesis',claimObject:'Proposal',gradedOutcomes:[
  {id:'grade_a',capability:'evidence_revision',outcome:'success',source:'synthetic:independent_grader'}
 ]});
 assert.equal(result.claim.assessment,'contested');
 assert.equal(result.evidence.length,3);
 assert.equal(result.contradictions.length,2);
 assert.equal(result.beliefHistory.length,3);
 assert.equal(result.reliability.estimatedReliability,2/3);
 assert.equal(result.selfModelHistory.length,1);
 assert.throws(()=>evaluateEvidence([{text:'Hypothesis supports proposal.'}],{claimSubject:'Hypothesis',claimObject:'Proposal'}));
});
