// Explicit, synthetic evidence lifecycle and source-audit ledger.
// No network, identity authentication, inferred expiry, or inferred correction.
import {buildEvidenceGraph} from './cognitive-evidence-graph.mjs';
const safeId=x=>typeof x==='string'&&/^[a-z][a-z0-9_-]{1,63}$/.test(x);
const originId=x=>typeof x==='string'&&/^synthetic:[a-z0-9_-]{1,80}$/i.test(x);
const origin=m=>m.origin||m.source;
const relations=m=>buildEvidenceGraph([m]).filter(e=>e.modality==='asserted').map(e=>JSON.stringify([e.subject,e.object]));
export function appendEvidenceEvents(previous,memory,events,cycle){
 if(!Array.isArray(previous)||!Array.isArray(events)||previous.length+events.length>1000)throw new TypeError('Event bounds exceeded');
 const ledger=structuredClone(previous);
 const byId=new Map(memory.map(m=>[m.id,m]));
 for(const e of events){
  if(!safeId(e?.id)||ledger.some(x=>x.id===e.id)||!originId(e.reviewer))throw new TypeError('Invalid or duplicate evidence event');
  if(e.kind==='expiry'){
   if(!byId.has(e.memoryId)||!Number.isInteger(e.validUntil)||e.validUntil<1||e.validUntil>100)throw new TypeError('Invalid expiry');
   if(ledger.some(x=>x.kind==='expiry'&&x.memoryId===e.memoryId))throw new Error('Expiry already specified');
   if(Object.keys(e).some(k=>!['id','kind','reviewer','memoryId','validUntil'].includes(k)))throw new TypeError('Unexpected expiry field');
  }else if(e.kind==='supersession'){
   const old=byId.get(e.oldId),replacement=byId.get(e.newId);
   if(!old||!replacement||memory.indexOf(old)>=memory.indexOf(replacement)||origin(old)!==origin(replacement))throw new TypeError('Supersession requires later evidence from same origin');
   const a=relations(old),b=relations(replacement);
   if(a.length!==1||b.length!==1||a[0]!==b[0])throw new TypeError('Supersession must refer to same explicit relation');
   if(ledger.some(x=>x.kind==='supersession'&&x.oldId===e.oldId))throw new Error('Evidence already superseded');
   if(Object.keys(e).some(k=>!['id','kind','reviewer','oldId','newId'].includes(k)))throw new TypeError('Unexpected supersession field');
  }else if(e.kind==='audit'){
   if(!originId(e.origin)||!safeId(e.caseId)||typeof e.correct!=='boolean')throw new TypeError('Invalid historical source audit');
   if(ledger.some(x=>x.kind==='audit'&&x.origin===e.origin&&x.caseId===e.caseId))throw new Error('Duplicate source audit case');
   if(Object.keys(e).some(k=>!['id','kind','reviewer','origin','caseId','correct'].includes(k)))throw new TypeError('Unexpected audit field');
  }else throw new TypeError('Unknown evidence event');
  ledger.push({...structuredClone(e),receivedCycle:cycle});
 }
 return ledger;
}
export function selectCurrentEvidence(memory,ledger,cycle,{temporal=true,reliability=true}={}){
 const audits=new Map();
 for(const e of ledger.filter(e=>e.receivedCycle<=cycle&&e.kind==='audit')){
  const entry=audits.get(e.origin)||{samples:0,successes:0};
  entry.samples++;entry.successes+=Number(e.correct);audits.set(e.origin,entry);
 }
 const sourceEstimates=Array.from(audits,([origin,s])=>({...s,origin,estimate:(s.successes+1)/(s.samples+2),
  excluded:s.samples>=3&&(s.successes+1)/(s.samples+2)<=0.4}));
 const unreliable=new Set(sourceEstimates.filter(s=>s.excluded).map(s=>s.origin));
 const visible=ledger.filter(e=>e.receivedCycle<=cycle);
 const active=[],excluded=[];
 for(const m of memory){
  const reasons=[];
  if(temporal&&visible.some(e=>e.kind==='expiry'&&e.memoryId===m.id&&cycle>=e.validUntil))reasons.push('expired');
  if(temporal&&visible.some(e=>e.kind==='supersession'&&e.oldId===m.id))reasons.push('superseded');
  if(reliability&&unreliable.has(origin(m)))reasons.push('low-historical-reliability');
  if(reasons.length)excluded.push({id:m.id,origin:origin(m),reasons});else active.push(m);
 }
 return {active,excluded,sourceEstimates,caveat:'Validity, correction and historical audit records are explicitly supplied by a synthetic evaluator. Reviewers and independence are not authenticated. Unknown sources are not verified; low reliability is a conservative exclusion heuristic, not proof of falsehood.'};
}
