import {reviewProperty} from './experience-v12.mjs';
// Bounded ordered observations; replay only, never action authority or ingestion.
export function reviewSequence(c,w,j,{indices,property,asOf=128}={}){
 const abstain=()=>Object.freeze({status:'abstain',authority:false,ingestion:false});
 if(!Array.isArray(indices)||indices.length<3||indices.length>6||typeof property!=='string')return abstain();
 for(let i=0;i<indices.length;i++)if(!Object.hasOwn(indices,i)||!Number.isSafeInteger(indices[i])||indices[i]<0||(i&&indices[i]<=indices[i-1]))return abstain();
 const rs=indices.map(index=>reviewProperty(c,w,j,{index,property,asOf}));
 if(rs.some(r=>r.status!=='available'||r.domain!==rs[0].domain||typeof r.value!==typeof rs[0].value)||new Set(rs.map(r=>r.evidenceId)).size!==rs.length)return abstain();
 const vals=rs.map(r=>r.value), rel=(a,b)=>typeof a==='number'?(b>a?'increase':b<a?'decrease':'equal'):(Object.is(a,b)?'same':'different');
 return Object.freeze({status:'available',scope:'toy-simulation',domain:rs[0].domain,property,relations:Object.freeze(vals.slice(1).map((v,i)=>rel(vals[i],v))),endpoint:rel(vals[0],vals.at(-1)),evidenceIds:Object.freeze(rs.map(r=>r.evidenceId)),authority:false,ingestion:false});
}
export function verifySequence(c,w,j,q,p){
 const r=reviewSequence(c,w,j,q),result=status=>Object.freeze({status,authority:false,ingestion:false});
 if(r.status!=='available')return result('abstain');
 const same=(a,b)=>Array.isArray(a)&&a.length===b.length&&b.every((v,i)=>Object.hasOwn(a,i)&&a[i]===v);
 return result(p&&p.status===r.status&&p.scope===r.scope&&p.domain===r.domain&&p.property===r.property&&p.endpoint===r.endpoint&&p.authority===false&&p.ingestion===false&&same(p.relations,r.relations)&&same(p.evidenceIds,r.evidenceIds)?'consistent':'contradicted');
}
