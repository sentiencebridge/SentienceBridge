import {provenanceReview} from './inventory-provenance-v37.mjs';
import {queue} from './inventory-review-v19.mjs';
// Recompute exact report, ignore object key order, reject added fields or changed arrays.
function canon(v){if(Array.isArray(v))return v.map(canon);if(v&&typeof v==='object')return Object.fromEntries(Object.keys(v).sort().map(k=>[k,canon(v[k])]));return v;}
export async function verifyReview(report,e,a,b,m,subtle=globalThis.crypto?.subtle){
 try{const r=await provenanceReview(e,a,b,m,subtle);if(r.status!=='review_only')return false;const expected={...r,review_queue:queue(r).items};return JSON.stringify(canon(report))===JSON.stringify(canon(expected));}catch{return false;}
}
