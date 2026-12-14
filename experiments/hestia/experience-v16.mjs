// V16: replay-grounded three-observation relationship, read-only.
import {reviewProperty} from './experience-v12.mjs';
export function compareSeries(c,w,j,{indices,property,asOf=128}={}){
 const abstain=()=>Object.freeze({status:'abstain',authority:false,ingestion:false});
 if(!Array.isArray(indices)||indices.length!==3||indices.some((v,i)=>!Number.isInteger(v)||v<0||(i>0&&v<=indices[i-1])))return abstain();
 const rs=indices.map(index=>reviewProperty(c,w,j,{index,property,asOf}));
 if(rs.some(r=>r.status!=='available'||r.domain!==rs[0].domain||typeof r.value!==typeof rs[0].value))return abstain();
 const values=rs.map(r=>r.value);
 const relations=values.slice(1).map((v,i)=>typeof v==='number'?(v>values[i]?'increase':v<values[i]?'decrease':'equal'):(Object.is(v,values[i])?'same':'different'));
 return Object.freeze({status:'available',domain:rs[0].domain,property,relations:Object.freeze(relations),evidenceIds:Object.freeze(rs.map(r=>r.evidenceId)),scope:'toy-simulation',authority:false,ingestion:false});
}
