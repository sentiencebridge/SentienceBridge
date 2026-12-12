// Explicit unknown lineage is not proof of an unrelated source.
// The metadata convention is public to the simulator, not a hidden label.
import {relationalFeatures,chooseRelational} from './cognitive-relational-action.mjs';
import {planningState} from './cognitive-research-planner.mjs';
export const unknownLineage=d=>d.lineageStatus==='unknown'||(typeof d.origin==='string'&&d.origin.startsWith('synthetic:unresolved_descriptor_'));
export function uncertainFeatures(descriptors,state,report,left,stagnation=0,{representation=true,softGate=true}={}){
 const f=relationalFeatures(descriptors,state,report,left,stagnation),s=planningState(state,report);
 const unknown=descriptors.filter(d=>d.topic==='target'&&unknownLineage(d));
 const knownVotes=new Set(s.votes.map(v=>v.origin));
 const unknownReports=unknown.filter(d=>d.kind==='report').length;
 const unknownAudits=unknown.filter(d=>d.kind==='audit').length;
 const classes=f.classes.map(c=>{
  const d=descriptors.find(x=>x.id===c.id);
  const ownUnknown=unknownLineage(d);
  const couldLink=d.kind==='audit'&&c.type==='audit-unseen'&&
   (ownUnknown?(knownVotes.size>0||descriptors.some(x=>x.kind==='report'&&x.topic==='target')):unknownReports>0);
  const possibleAudit=d.kind==='report'&&(ownUnknown?descriptors.some(x=>x.kind==='audit'&&x.topic==='target'):unknownAudits>0);
  // An unlinked audit is still potentially relevant if the declared lineage
  // of one endpoint is explicitly missing. Never infer the actual identity.
  const eligible=c.eligible||(softGate&&d.topic==='target'&&couldLink);
  const detail=representation?c.detail+':'+(ownUnknown?'unknown-origin':'declared-origin')+':'+(couldLink||possibleAudit?'possible-link':'no-extra-link'):c.detail;
  return {...c,detail,eligible,ownUnknown,couldLink,possibleAudit};
 });
 return {...f,classes,unknownCount:unknown.length};
}
export function chooseUncertain(model,features,baseId,used){
 return chooseRelational(model,features,baseId,used);
}
