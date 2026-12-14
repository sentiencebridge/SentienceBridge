// V12: read-only property review for multi-environment observations.
import {experienceRecords} from './experience-v11.mjs';
export function reviewProperty(c,w,j,{index,property,asOf=128}={}){
 const p=experienceRecords(c,w,j,asOf),r=p.records[index];
 if(!Number.isInteger(index)||index<0||typeof property!=='string'||!r||!Object.hasOwn(r.properties,property))return Object.freeze({status:'abstain',authority:false,ingestion:false});
 return Object.freeze({status:'available',domain:r.domain,property,value:r.properties[property],evidenceId:r.evidenceId,sequence:r.sequence,scope:'toy-simulation',authority:false,ingestion:false});
}
export function verifyProperty(c,w,j,query,value){
 const r=reviewProperty(c,w,j,query);
 return Object.freeze({status:r.status!=='available'?'abstain':Object.is(value,r.value)?'consistent':'contradicted',authority:false,ingestion:false});
}
