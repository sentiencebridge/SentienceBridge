// Pure sandbox simulation. This never writes to a database or production beliefs.
// Approval is caller-supplied; identity authentication is NOT performed here.
import {emptyBeliefs,reviseBelief} from './cognitive-belief-revision.mjs';
import {buildEvidenceGraph} from './cognitive-evidence-graph.mjs';
import {assessExternalVerification} from './cognitive-external-verification.mjs';
import {adjudicateVerification} from './cognitive-verification-adjudication.mjs';
import {proposeVerifiedBeliefUpdates} from './cognitive-verified-belief-proposals.mjs';

const claimIdPattern=/^[a-z][a-z0-9_-]{1,63}$/;
export function simulateVerifiedBeliefRevision(memories,{claimId,claimSubject,claimObject,verificationChecks=[],authenticatedVerifiers=[]}={}){
 if(!claimIdPattern.test(claimId??''))throw new TypeError('Safe claim id required');
 if(typeof claimSubject!=='string'||!claimSubject.trim()||typeof claimObject!=='string'||!claimObject.trim())throw new TypeError('Explicit claim relation required');
 if(!Array.isArray(memories)||memories.length>200||!memories.every(m=>m&&typeof m.text==='string'&&typeof m.source==='string'&&m.source.trim()))throw new TypeError('Source-attributed memories required');
 if(!Array.isArray(authenticatedVerifiers)||!authenticatedVerifiers.every(x=>typeof x==='string'&&x.trim()))throw new TypeError('Invalid approved verifier list');
 const matching=new Set(buildEvidenceGraph(memories).filter(e=>e.subject===claimSubject.trim().toLowerCase()&&e.object===claimObject.trim().toLowerCase()&&e.predicate==='supports'&&e.modality==='asserted').map(e=>e.evidence.memoryIndex));
 const verification=assessExternalVerification(memories,verificationChecks);
 const adjudications=adjudicateVerification(verification.checks);
 // Only the actual checks, not an arbitrary caller-supplied list, determine
 // which verifiers contributed to each evidence item.
 const proposals=proposeVerifiedBeliefUpdates({
  evidence:memories.map((_,memoryIndex)=>({verifiers:[...new Set(verification.checks.filter(c=>c.memoryIndex===memoryIndex).map(c=>c.verifier))]})),
  adjudications,
  authenticatedVerifiers
 });
 let beliefs=emptyBeliefs();
 const applied=[],held=[];
 for(const proposal of proposals){
  const memory=memories[proposal.memoryIndex];
  if(!proposal.eligible||proposal.proposal!=='consider-support'||!matching.has(proposal.memoryIndex)){held.push({memoryIndex:proposal.memoryIndex,reason:!matching.has(proposal.memoryIndex)?'claim-relevance-unconfirmed':proposal.proposal==='consider-rejection'?'refutation-requires-claim-mapping':proposal.reason});continue;}
  // Preserve the original source attribution. Reviewer votes never become
  // independent source votes; they gate an observation from the evidence item.
  // Refuting a memory is NOT logically equivalent to contradicting the target claim.
  // A claim-mapping review is required before any negative update.
  const stance='supports';
  beliefs=reviseBelief(beliefs,{
   claimId,evidenceId:'verified_evidence_'+proposal.memoryIndex,
   source:memory.origin?.trim()||memory.source.trim(),stance
  });
  applied.push({memoryIndex:proposal.memoryIndex,stance});
 }
 return {claim:beliefs.claims[claimId]??{assessment:'unassessed',evidence:[]},
  history:beliefs.history,applied,held,proposals,
  caveat:'This is a nonpersistent sandbox simulation. Caller-provided reviewer approvals are not authenticated here; verified/refuted labels and relevance are not independently established. Never deploy as an authorization mechanism.'};
}
