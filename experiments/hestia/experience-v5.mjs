// V5: explicit question/episode separation for learned retrieval, no answer or authority.
import {recallTrialSequence,recallConcept} from './experience-v4.mjs';
export function experientialQuestion(catalog,world,journal,q){
 if(!q||Object.getPrototypeOf(q)!==Object.prototype||Object.keys(q).some(k=>!['plant','earlier','later','asOf','limit'].includes(k)))throw Error('query');
 const {plant,earlier,later,asOf=128,limit=16}=q;
 if(![0,1].includes(plant)||!Number.isInteger(earlier)||!Number.isInteger(later)||earlier<1||earlier>=later||later>asOf)throw Error('time');
 const {events}=recallTrialSequence(catalog,world,journal,asOf,limit);
 if(!events.some(e=>e.sequence===earlier)||!events.some(e=>e.sequence===later))return {status:'insufficient-evidence',authority:false,ingestion:false};
 return {status:'review-required',question:{plant,earlier,later},asOf,events,scope:'toy-simulation',authority:false,ingestion:false};
}
export function conceptEvidence(catalog,world,journal,ids,asOf=128){
 if(!Array.isArray(ids)||ids.length<1||ids.length>8||new Set(ids).size!==ids.length)throw Error('concept query');
 const rows=ids.map(id=>recallConcept(catalog,world,journal,id,asOf));
 return {status:rows.every(r=>r.status==='review-required')?'review-required':'insufficient-evidence',evidence:rows.filter(r=>r.status==='review-required'),missing:ids.filter((_,i)=>rows[i].status!=='review-required'),authority:false,ingestion:false};
}
