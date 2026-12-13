// Deterministic, isolated evidence-to-belief pipeline. No production data or actions.
import {buildEvidenceGraph,findContradictions} from './cognitive-evidence-graph.mjs';
import {emptyBeliefs,reviseBelief} from './cognitive-belief-revision.mjs';
import {inspectSourceProvenance} from './cognitive-source-provenance.mjs';
import {assessEvidenceProvenance} from './cognitive-evidence-quality.mjs';
import {assessExternalVerification} from './cognitive-external-verification.mjs';
import {adjudicateVerification} from './cognitive-verification-adjudication.mjs';
import {emptySelfModel,addObservation,predictReliability} from './cognitive-self-model.mjs';

const safeClaimId=(subject,object)=>'claim_'+[subject,object].join('_').replace(/[^a-z0-9_]/g,'_').replace(/_+/g,'_').slice(0,57);
export function evaluateEvidence(memories,{claimSubject,claimObject,gradedOutcomes=[],verificationChecks=[]}={}){
 if(!Array.isArray(memories)||memories.length>200||!memories.every(m=>m&&typeof m.text==='string'&&typeof m.source==='string'&&m.source.trim()))throw new TypeError('Expected bounded, source-attributed memories');
 if(typeof claimSubject!=='string'||typeof claimObject!=='string'||!claimSubject.trim()||!claimObject.trim())throw new TypeError('Explicit claim subject and object required');
 if(!Array.isArray(gradedOutcomes)||gradedOutcomes.length>200)throw new TypeError('Invalid graded outcomes');
 // An explicit, externally supplied origin groups syndicated copies together.
 // Do not infer that different URLs are independent or invent source lineage.
 const canonicalMemories=memories.map(m=>{
  if(m.origin!==undefined&&(typeof m.origin!=='string'||!m.origin.trim()))throw new TypeError('Invalid explicit origin');
  return {...m,source:m.origin?.trim()||m.source};
 });
 const provenance=inspectSourceProvenance(memories);
 const evidenceQuality=assessEvidenceProvenance(memories);
 const externalVerification=assessExternalVerification(memories,verificationChecks);
 const verificationAdjudication=adjudicateVerification(externalVerification.checks);
 const edges=buildEvidenceGraph(canonicalMemories);
 const subject=claimSubject.trim().toLowerCase(),object=claimObject.trim().toLowerCase();
 const relevant=edges.filter(e=>e.subject===subject&&e.object===object&&e.modality==='asserted'&&['supports','contradicts'].includes(e.predicate));
 const claimId=safeClaimId(subject,object);
 let beliefs=emptyBeliefs();
 for(const [index,edge] of relevant.entries()){
  beliefs=reviseBelief(beliefs,{claimId,evidenceId:'evidence_'+index,source:edge.evidence.source,stance:edge.predicate});
 }
 let selfModel=emptySelfModel();
 for(const outcome of gradedOutcomes)selfModel=addObservation(selfModel,outcome);
 const claim=beliefs.claims[claimId]??{assessment:'unassessed',evidence:[]};
 return {
  claim:{subject,object,assessment:claim.assessment},
  evidence:claim.evidence,
  contradictions:findContradictions(relevant),
  provenance,
  evidenceQuality,
  externalVerification,
  verificationAdjudication,
  beliefHistory:beliefs.history,
  reliability:predictReliability(selfModel,'evidence_revision'),
  selfModelHistory:selfModel.revisionHistory,
  caveat:'Shared origins are grouped only when explicit origin metadata is supplied; other source labels are not verified independence. Graded outcomes must come from an external evaluator. No production learning occurs.'
 };
}
