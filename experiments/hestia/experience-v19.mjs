import {reviewSequence,verifySequence} from './experience-v18.mjs';
const ord=['first','second','third','fourth','fifth','sixth'];
// Explicit, narrow text contract; not a learned parser. No actions or ingestion.
export function parseSequence(text){
 if(typeof text!=='string'||text.length>180)return null;
 const m=/^(?:compare (color|shape|daylight) across (first|second|third|fourth|fifth|sixth) (first|second|third|fourth|fifth|sixth) (first|second|third|fourth|fifth|sixth) observations|across (first|second|third|fourth|fifth|sixth) (first|second|third|fourth|fifth|sixth) (first|second|third|fourth|fifth|sixth) observations compare (color|shape|daylight))$/.exec(text);
 if(!m)return null;const property=m[1]??m[8],indices=(m[1]?m.slice(2,5):m.slice(5,8)).map(v=>ord.indexOf(v));
 if(!indices.every((v,i)=>v>=0&&(!i||v>indices[i-1])))return null;
 return Object.freeze({property,indices:Object.freeze(indices)});
}
const abstain=()=>Object.freeze({status:'abstain',authority:false,ingestion:false});
export function reviewTextSequence(c,w,j,text){const q=parseSequence(text);return q?reviewSequence(c,w,j,q):abstain()}
export function verifyTextSequence(c,w,j,text,p){const q=parseSequence(text);return q?verifySequence(c,w,j,q,p):abstain()}
