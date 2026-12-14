import {compareSeries} from './experience-v16.mjs';
// Independent replay comparison; no journal writes or action permission.
export function verifySeries(c,w,j,q,proposal){
 const r=compareSeries(c,w,j,q);
 if(r.status!=='available')return Object.freeze({status:'abstain',authority:false,ingestion:false});
 const same=(a,b)=>Array.isArray(a)&&a.length===b.length&&b.every((v,i)=>Object.hasOwn(a,i)&&a[i]===v);
 const ok=proposal&&proposal.scope===r.scope&&proposal.domain===r.domain&&proposal.property===r.property&&proposal.authority===false&&proposal.ingestion===false&&same(proposal.evidenceIds,r.evidenceIds)&&same(proposal.relations,r.relations);
 return Object.freeze({status:ok?'consistent':'contradicted',authority:false,ingestion:false});
}
