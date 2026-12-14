// V13: replay-backed relationships between two observations, with explicit domain checks.
import {reviewProperty} from './experience-v12.mjs';
export function compareProperties(c,w,j,{earlier,later,property,asOf=128}={}){
 const abstain=()=>Object.freeze({status:'abstain',authority:false,ingestion:false});
 if(!Number.isInteger(earlier)||!Number.isInteger(later)||earlier<0||later<=earlier)return abstain();
 const a=reviewProperty(c,w,j,{index:earlier,property,asOf}),b=reviewProperty(c,w,j,{index:later,property,asOf});
 if(a.status!=='available'||b.status!=='available'||a.domain!==b.domain||typeof a.value!==typeof b.value)return abstain();
 const numeric=typeof a.value==='number';
 const relation=numeric?(b.value>a.value?'increase':b.value<a.value?'decrease':'equal'):(Object.is(a.value,b.value)?'same':'different');
 return Object.freeze({status:'available',domain:a.domain,property,relation,evidenceIds:Object.freeze([a.evidenceId,b.evidenceId]),scope:'toy-simulation',authority:false,ingestion:false});
}
