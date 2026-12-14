import {reviewSequence,verifySequence} from './experience-v18.mjs';
const ord=['first','second','third','fourth','fifth','sixth'];
// Bounded variable-length text query. No authority, persistent ingestion or action.
export function parseSequence(text){if(typeof text!=='string'||text.length>180)return null;
 const m=/^compare (color|shape|daylight) across ((?:first|second|third|fourth|fifth|sixth)(?: (?:first|second|third|fourth|fifth|sixth)){2,5}) observations$/.exec(text);
 if(!m)return null;const indices=m[2].split(' ').map(v=>ord.indexOf(v));if(!indices.every((v,i)=>v>=0&&(!i||v>indices[i-1])))return null;
 return Object.freeze({property:m[1],indices:Object.freeze(indices)})}
const abstain=()=>Object.freeze({status:'abstain',authority:false,ingestion:false});
export function reviewTextSequence(c,w,j,text){const q=parseSequence(text);return q?reviewSequence(c,w,j,q):abstain()}
export function verifyTextSequence(c,w,j,text,p){const q=parseSequence(text);return q?verifySequence(c,w,j,q,p):abstain()}
