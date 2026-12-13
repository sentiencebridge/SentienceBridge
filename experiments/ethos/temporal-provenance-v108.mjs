import {freshReview} from './fresh-review-v107.mjs';
// Claimed derivations cannot predate their inputs; provenance remains externally attested.
export function temporalReview(records,claims,now,maxAge=128){
 const invalid=()=>({reviewRequired:true,reason:'invalid_derivation_time',authority:false});
 if(!Array.isArray(records)||records.length>128)return invalid();
 const map=new Map();
 for(const r of records){if(!r||typeof r.id!=='string'||map.has(r.id)||!Number.isSafeInteger(r.observedAt)||!Array.isArray(r.parents)||r.parents.length>16||new Set(r.parents).size!==r.parents.length)return invalid();map.set(r.id,r);}
 for(const r of records)for(const p of r.parents){const parent=map.get(p);if(!parent||parent.observedAt>r.observedAt)return invalid();}
 return freshReview(records,claims,now,maxAge);
}