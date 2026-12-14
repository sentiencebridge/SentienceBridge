// V14: directional comparison, retaining both referenced observation identities.
import {reviewProperty} from './experience-v12.mjs';
export function directedProperty(c,w,j,{reference,target,property,asOf=128}={}){
 const abstain=()=>Object.freeze({status:'abstain',authority:false,ingestion:false});
 if(!Number.isInteger(reference)||!Number.isInteger(target)||reference<0||target<0||reference===target)return abstain();
 const a=reviewProperty(c,w,j,{index:reference,property,asOf}),b=reviewProperty(c,w,j,{index:target,property,asOf});
 if(a.status!=='available'||b.status!=='available'||a.domain!==b.domain||typeof a.value!==typeof b.value)return abstain();
 const relation=typeof a.value==='number'?(b.value>a.value?'greater':b.value<a.value?'less':'equal'):(Object.is(a.value,b.value)?'same':'different');
 return Object.freeze({status:'available',domain:a.domain,property,relation,referenceId:a.evidenceId,targetId:b.evidenceId,scope:'toy-simulation',authority:false,ingestion:false});
}
