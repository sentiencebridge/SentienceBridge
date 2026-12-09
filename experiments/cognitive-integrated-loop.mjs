// Deterministic, isolated evidence-to-belief pipeline. No production data or actions.
import {buildEvidenceGraph,findContradictions} from './cognitive-evidence-graph.mjs';
import {emptyBeliefs,reviseBelief} from './cognitive-belief-revision.mjs';
import {emptySelfModel,addObservation,predictReliability} from './cognitive-self-model.mjs';

const safeClaimId=(subject,object)=>'claim_'+[subject,object].join('_').replace(/[^a-z0-9_]/g,'_').replace(/_+/g,'_').slice(0,57);
export function evaluateEvidence(memories,{claimSubject,claimObject,gradedOutcomes=[]}={}){
 if(!Array.isArray(memories)||memories.length>200||!memories.every(m=>m&&typeof m.text==='string'&&typeof m.source==='string'&&m.source.trim()))throw new TypeError('Expected bounded, source-attributed memories');
 if(typeof claimSubject!=='string'||typeof claimObject!=='string'||!claimSubject.trim()||!claimObject.trim())throw new TypeError('Explicit claim subject and object required');
 if(!Array.isArray(gradedOutcomes)||gradedOutcomes.length>200)throw new TypeError('Invalid graded outcomes');
 const edges=buildEvidenceGraph(memories);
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
  beliefHistory:beliefs.history,
  reliability:predictReliability(selfModel,'evidence_revision'),
  selfModelHistory:selfModel.revisionHistory,
  caveat:'Source labels are not verified independence; graded outcomes must come from an external evaluator. No production learning occurs.'
 };
}
