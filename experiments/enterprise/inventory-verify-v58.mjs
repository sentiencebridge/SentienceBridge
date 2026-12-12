import {provenanceReview} from './inventory-provenance-v54.mjs';
import {queue} from './inventory-review-v19.mjs';
// Strict structural comparison: no inherited keys, omitted undefined or non-JSON values.
function equal(a,b){if(a===b)return true;if(a===null||b===null||typeof a!=='object'||typeof b!=='object'||Array.isArray(a)!==Array.isArray(b))return false;
 if(Reflect.ownKeys(a).some(k=>typeof k==='symbol'||k!=='length'&&(!Object.getOwnPropertyDescriptor(a,k).enumerable||!Object.hasOwn(Object.getOwnPropertyDescriptor(a,k),'value'))))return false;
 if(Array.isArray(a)){if(Object.getPrototypeOf(a)!==Array.prototype)return false;return a.length===b.length&&Array.from({length:a.length},(_,i)=>Object.hasOwn(a,i)&&equal(a[i],b[i])).every(Boolean)&&Object.keys(a).length===a.length;}
 if(Object.getPrototypeOf(a)!==Object.prototype&&Object.getPrototypeOf(a)!==null)return false;
 const keys=Object.keys(a),other=Object.keys(b);return keys.length===other.length&&keys.every(k=>Object.hasOwn(b,k)&&equal(a[k],b[k]));}
export async function verifyReview(report,e,a,b,m,subtle=globalThis.crypto?.subtle){try{const r=await provenanceReview(e,a,b,m,subtle);return r.status==='review_only'&&equal(report,{...r,review_queue:queue(r).items});}catch{return false;}}
