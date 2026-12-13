import {temporalReview} from './temporal-provenance-v108.mjs';
// Source-group assignments must be supplied by a trusted verifier; same group is not independent.
export function domainReview(records,claims,now,maxAge=128){
 const invalid=()=>({reviewRequired:true,reason:'invalid_source_groups',authority:false});
 if(!Array.isArray(records)||records.length>128)return invalid();
 const roots=new Map(),expanded=[];
 for(const r of records){if(!r||!Array.isArray(r.parents)||typeof r.id!=='string'||r.id.startsWith('group:'))return invalid();
 if(!r.parents.length){if(typeof r.sourceGroup!=='string'||!/^[a-zA-Z0-9_-]{1,64}$/.test(r.sourceGroup))return invalid();const k='group:'+r.sourceGroup;roots.set(k,Math.min(roots.get(k)??r.observedAt,r.observedAt));expanded.push({...r,parents:[k]});}else expanded.push(r);}
 for(const [id,observedAt] of roots)expanded.push({id,observedAt,parents:[]});
 return temporalReview(expanded,claims,now,maxAge);
}