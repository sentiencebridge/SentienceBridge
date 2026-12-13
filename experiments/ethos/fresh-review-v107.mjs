import {review} from './conflict-groups-v106.mjs';
// Reject malformed evidence, future timestamps, and duplicates before any voting.
export function freshReview(records,claims,now,maxAge=128){
 const invalid=()=>({reviewRequired:true,reason:'stale_or_invalid',authority:false});
 if(!Number.isSafeInteger(now)||now<0||!Number.isSafeInteger(maxAge)||maxAge<0||!Array.isArray(records)||records.length>4096||!Array.isArray(claims)||claims.length>4096)return invalid();
 const ids=new Set();
 for(const r of records){if(!r||typeof r.id!=='string'||!r.id||ids.has(r.id)||!Number.isSafeInteger(r.observedAt)||r.observedAt<0||r.observedAt>now||now-r.observedAt>maxAge)return invalid();ids.add(r.id);}
 const seen=new Set();for(const c of claims){if(!c||!ids.has(c.id)||seen.has(c.id))return invalid();seen.add(c.id);}
 try{return review(records,claims);}catch{return invalid();}
}
