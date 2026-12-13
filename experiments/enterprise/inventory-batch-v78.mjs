import {parse} from './inventory-engine-v15.mjs';import {provenanceReview} from './inventory-provenance-v54.mjs';import {queue} from './inventory-review-v19.mjs';import {verifiedSummary} from './inventory-summary-v68.mjs';
// Partition by product+serial, not location; all copies of one identity stay together.
export async function batchReviewV78(expected,first,second,meta,subtle){
 const h='product,serial,location\n';if(![expected,first,second].every(x=>Array.isArray(x)&&x.length<=16))throw Error('batch limit');
 const sets=[expected,first,second].map(parts=>parts.flatMap(parse));if(sets.some(s=>s.length>16000))throw Error('total limit');
 const count=64,parts=sets.map(s=>{const out=Array.from({length:count},()=>[]);for(const r of s){let v=2166136261;for(const c of r[0]+'|'+r[1])v=Math.imul(v^c.charCodeAt(0),16777619)>>>0;out[v%count].push(r.join(','));}return out;});
 const summaries=[],details=[];for(let i=0;i<count;i++){if(parts.some(p=>p[i].length>2000))throw Error('partition limit');if(parts.every(p=>p[i].length===0))continue;const input=parts.map(p=>h+p[i].join('\n')+(p[i].length?'\n':''));const x=await provenanceReview(...input,meta,subtle),r={...x,review_queue:queue(x).items};const s=await verifiedSummary(r,...input,meta,subtle);if(!s)throw Error('verification failed');summaries.push(s);details.push(...r.review_queue);}
 const counts=Object.fromEntries(['duplicate','recount_disagreement','coverage','consistent_discrepancy'].map(k=>[k,summaries.reduce((s,x)=>s+(x.counts[k]??0),0)]));
 return {details:details.sort((a,b)=>a.priority-b.priority||a.product.localeCompare(b.product)||a.serial.localeCompare(b.serial)),counts,review:Object.values(counts).reduce((s,x)=>s+x,0),records:summaries.reduce((s,x)=>s+x.records,0),disagreement:summaries.reduce((s,x)=>s+(x.counts.recount_disagreement??0),0),batches:summaries.length,adjustment_allowed:false};
}
