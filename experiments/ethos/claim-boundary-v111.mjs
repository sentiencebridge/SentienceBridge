import {verifiedReview} from './provenance-boundary-v110.mjs';
// Claims may cite original verified records, never internally synthesized group nodes.
export function strictReview(records,claims,now,attestations){
 const invalid=()=>({reviewRequired:true,reason:'invalid_claim_scope',authority:false});
 if(!Array.isArray(records)||records.length>64||!Array.isArray(claims)||claims.length>64)return invalid();
 const ids=new Set(records.map(r=>r?.id));
 if(ids.size!==records.length||claims.some(c=>!c||typeof c.id!=='string'||!ids.has(c.id)||c.id.startsWith('group:')||!['support','oppose'].includes(c.position)))return invalid();
 return verifiedReview(records,claims,now,attestations);
}