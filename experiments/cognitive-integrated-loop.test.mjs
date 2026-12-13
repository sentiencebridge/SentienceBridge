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


test('pipeline abstains without evidence and excludes modal claims from firm belief votes',()=>{
 const noEvidence=evaluateEvidence([],{claimSubject:'Hypothesis',claimObject:'Proposal'});
 assert.equal(noEvidence.claim.assessment,'unassessed');
 assert.equal(noEvidence.evidence.length,0);
 assert.equal(noEvidence.reliability.assessment,'unknown');
 const modal=evaluateEvidence([
  {text:'Hypothesis may support proposal.',source:'synthetic:modal_a'},
  {text:'Hypothesis may support proposal.',source:'synthetic:modal_b'}
 ],{claimSubject:'Hypothesis',claimObject:'Proposal'});
 assert.equal(modal.claim.assessment,'unassessed');
 assert.equal(modal.evidence.length,0);
});
test('pipeline does not turn repeated source assertions into independent support',()=>{
 const result=evaluateEvidence([
  {text:'Hypothesis supports proposal.',source:'synthetic:same'},
  {text:'Hypothesis supports proposal.',source:'synthetic:same'}
 ],{claimSubject:'Hypothesis',claimObject:'Proposal'});
 assert.equal(result.claim.assessment,'insufficient-independent-evidence');
 assert.equal(result.evidence.length,1);
});
test('pipeline rejects duplicate graded outcomes rather than inflating its reliability',()=>{
 assert.throws(()=>evaluateEvidence([],{claimSubject:'Hypothesis',claimObject:'Proposal',gradedOutcomes:[
  {id:'grade_a',capability:'evidence_revision',outcome:'success',source:'synthetic:grader_a'},
  {id:'grade_a',capability:'evidence_revision',outcome:'success',source:'synthetic:grader_b'}
 ]}),/Duplicate observation id/);
});


test('shared origin collapses syndicated copies despite different source labels',()=>{
 const result=evaluateEvidence([
  {text:'Hypothesis supports proposal.',source:'synthetic:mirror_a',origin:'synthetic:original_story'},
  {text:'Hypothesis supports proposal.',source:'synthetic:mirror_b',origin:'synthetic:original_story'}
 ],{claimSubject:'Hypothesis',claimObject:'Proposal'});
 assert.equal(result.claim.assessment,'insufficient-independent-evidence');
 assert.equal(result.evidence.length,1);
});
test('distinct declared origins remain separate evidence contributions',()=>{
 const result=evaluateEvidence([
  {text:'Hypothesis supports proposal.',source:'synthetic:mirror_a',origin:'synthetic:original_a'},
  {text:'Hypothesis supports proposal.',source:'synthetic:mirror_b',origin:'synthetic:original_b'}
 ],{claimSubject:'Hypothesis',claimObject:'Proposal'});
 assert.equal(result.claim.assessment,'provisionally-supported');
});
test('malformed origin metadata is rejected',()=>{
 assert.throws(()=>evaluateEvidence([{text:'Hypothesis supports proposal.',source:'synthetic:a',origin:''}],{claimSubject:'Hypothesis',claimObject:'Proposal'}));
});


test('integrated result surfaces possible duplicates without silently changing assessment',()=>{
 const result=evaluateEvidence([
  {text:'Hypothesis supports proposal.',source:'synthetic:a'},
  {text:'Hypothesis supports proposal.',source:'synthetic:b'}
 ],{claimSubject:'Hypothesis',claimObject:'Proposal'});
 assert.equal(result.claim.assessment,'provisionally-supported');
 assert.equal(result.provenance.possibleDuplicates.length,1);
 assert.equal(result.provenance.sharedOrigins.length,0);
});
test('integrated result surfaces explicit shared origins and avoids double counting',()=>{
 const result=evaluateEvidence([
  {text:'Hypothesis supports proposal.',source:'synthetic:a',origin:'synthetic:article'},
  {text:'Hypothesis supports proposal.',source:'synthetic:b',origin:'synthetic:article'}
 ],{claimSubject:'Hypothesis',claimObject:'Proposal'});
 assert.equal(result.claim.assessment,'insufficient-independent-evidence');
 assert.equal(result.provenance.sharedOrigins.length,1);
});


test('integrated output separates provenance completeness from truth',()=>{
 const r=evaluateEvidence([
  {text:'Hypothesis supports proposal.',source:'synthetic:a',origin:'synthetic:doc_a',retrievedAt:'2026-12-09T12:00:00Z'},
  {text:'Hypothesis supports proposal.',source:'synthetic:b'}
 ],{claimSubject:'Hypothesis',claimObject:'Proposal'});
 assert.equal(r.evidenceQuality.completeCount,1);
 assert.equal(r.evidenceQuality.total,2);
 assert.ok(r.evidenceQuality.items.every(x=>x.quality==='unverified'));
});


test('integrated reasoning exposes external checks without silently changing beliefs',()=>{
 const r=evaluateEvidence([
  {text:'Hypothesis supports proposal.',source:'synthetic:a'},
  {text:'Hypothesis supports proposal.',source:'synthetic:b'}
 ],{claimSubject:'Hypothesis',claimObject:'Proposal',verificationChecks:[
  {id:'check_a',memoryIndex:0,status:'refuted',verifier:'synthetic:reviewer',method:'synthetic:independent_review'}
 ]});
 assert.equal(r.claim.assessment,'provisionally-supported');
 assert.equal(r.externalVerification.checks[0].status,'refuted');
 assert.equal(r.externalVerification.unverifiedCount,1);
});
