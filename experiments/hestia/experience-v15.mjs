// V15: independent evidence-role and relation consistency review.
import {directedProperty} from './experience-v14.mjs';
export function verifyDirectedProperty(c,w,j,query,proposal){
 const r=directedProperty(c,w,j,query);
 const status=r.status!=='available'?'abstain':proposal&&proposal.relation===r.relation&&proposal.referenceId===r.referenceId&&proposal.targetId===r.targetId?'consistent':'contradicted';
 return Object.freeze({status,authority:false,ingestion:false});
}
