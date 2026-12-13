import {domainReview} from './source-domains-v109.mjs';
// Do not let an input claim directly refer to internally synthesized group nodes.
export function verifiedReview(records,claims,now,attestations){
 const invalid=()=>({reviewRequired:true,reason:'unverified_source',authority:false});
 if(!Array.isArray(records)||records.length>64||!Array.isArray(attestations)||attestations.length>64)return invalid();
 const groups=new Map();
 for(const a of attestations){if(!a||typeof a.id!=='string'||groups.has(a.id)||typeof a.sourceGroup!=='string')return invalid();groups.set(a.id,a.sourceGroup);}
 const checked=[];
 for(const r of records){if(!r||typeof r.id!=='string'||r.id.startsWith('group:')||!Array.isArray(r.parents)||r.parents.some(p=>typeof p!=='string'||p.startsWith('group:')))return invalid();
 if(!r.parents.length){if(!groups.has(r.id))return invalid();checked.push({...r,sourceGroup:groups.get(r.id)});}else checked.push(r);}
 return domainReview(checked,claims,now);
}