// Experimental read-only adapter: workspace + verification diagnostics.
// No database access, authentication, model calls, or production integration.
import {buildEvidenceGraph} from './cognitive-evidence-graph.mjs';
import {examineQuestion} from './cognitive-reasoning-workspace.mjs';
import {evaluateEvidence} from './cognitive-integrated-loop.mjs';
import {simulateVerifiedBeliefRevision} from './cognitive-verified-belief-simulation.mjs';

export function inspectVerifiedReasoning(memories,{claimSubject,claimObject,claimId,verificationChecks=[],authenticatedVerifiers=[]}={}){
 if(typeof claimSubject!=='string'||!claimSubject.trim()||typeof claimObject!=='string'||!claimObject.trim())throw new TypeError('Explicit claim required');
 // Evaluate first to validate source metadata and verification references.
 const diagnostic=evaluateEvidence(memories,{claimSubject,claimObject,verificationChecks});
 const workspace=examineQuestion(buildEvidenceGraph(memories),claimSubject,claimObject);
 const simulation=simulateVerifiedBeliefRevision(memories,{
  claimId,claimSubject,claimObject,verificationChecks,authenticatedVerifiers
 });
 return {
  workspace,diagnostic,simulation,
  discrepancy:{
   sourceAssessment:diagnostic.claim.assessment,
   verificationGatedAssessment:simulation.claim.assessment,
   differs:diagnostic.claim.assessment!==simulation.claim.assessment
  },
  readOnly:true,
  caveat:'Sandbox inspection only. Reviewer approvals are caller-provided, not authenticated. No automatic belief updates or production deployment.'
 };
}
