import {canonical} from './decision-snapshot-v49.mjs';import {verifiedOutputBundle} from './verified-output-v55.mjs';
// At the transport boundary demand canonical source bytes, not a silently reparsed duplicate-key record.
export function verifiedWireBundle(lines,heads){
 if(!Array.isArray(lines)||lines.length>64)return null;
 try{if(lines.some(x=>typeof x!=='string'||x.length>32768||canonical(JSON.parse(x))!==x))return null;
 return verifiedOutputBundle(lines,heads);}catch{return null;}
}
