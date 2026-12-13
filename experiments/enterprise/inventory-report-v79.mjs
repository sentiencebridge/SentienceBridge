import {batchReviewV78} from './inventory-batch-v78.mjs';
const digest=async(s,subtle)=>Array.from(new Uint8Array(await subtle.digest('SHA-256',new TextEncoder().encode(s))),x=>x.toString(16).padStart(2,'0')).join('');
export async function seal(inputs,subtle=crypto.subtle){if(!Array.isArray(inputs)||inputs.length!==4||JSON.stringify(inputs).length>8000000)throw Error('input limit');const report=await batchReviewV78(...inputs,subtle);return {version:79,input_sha256:await digest(JSON.stringify(inputs),subtle),report,adjustment_allowed:false};}
export async function verify(record,inputs,subtle=crypto.subtle){try{return JSON.stringify(record)===JSON.stringify(await seal(inputs,subtle));}catch{return false;}}
