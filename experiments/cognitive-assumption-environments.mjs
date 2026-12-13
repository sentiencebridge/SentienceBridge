// ATMS-inspired finite assumption environments. No hypothesis is a fact.
// Enumerate equality patterns, including shared and distinct novel origins.
// This is not a general-purpose ATMS; bounded to two disputed observations.
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {correctedObservation} from './cognitive-provenance-attestation.mjs';
const valid=x=>typeof x==='string'&&/^synthetic:[a-z0-9_-]{1,80}$/i.test(x);
const copy=structuredClone;
function evaluate(input,assignments={},withhold=false){
 const disputed=new Set(input.ledger.records.filter(r=>r.status==='disputed').map(r=>r.reportId));
 let state=emptyTemporalCycle(),report;
 for(const p of [{observations:input.initial,events:input.initialEvents},...input.history]){
  const observations=p.observations.filter(m=>!withhold||!disputed.has(m.id)).map(m=>{
   const x=correctedObservation(m,input.ledger);return Object.hasOwn(assignments,m.id)?{...x,origin:assignments[m.id]}:x;
  });
  const r=runTemporalCycle(state,{claim:copy(input.claim),observations,events:copy(p.events)});
  state=r.state;report=r.report;
 }
 return report.claim.assessment;
}
export function buildEnvironments(input,{limit=128}={}){
 if(!Number.isInteger(limit)||limit<1||limit>256)throw Error('Invalid limit');
 const packets=[{observations:input.initial,events:input.initialEvents},...input.history];
 const ids=input.ledger.records.filter(r=>r.status==='disputed').map(r=>r.reportId).sort();
 const observations=packets.flatMap(p=>p.observations).map(m=>correctedObservation(m,input.ledger));
 const known=new Set(observations.map(m=>m.origin||m.source).filter(valid));
 for(const p of packets)for(const e of p.events)if(e.kind==='audit'&&valid(e.origin))known.add(e.origin);
 for(const r of input.ledger.records.filter(r=>r.status==='disputed'))for(const w of r.witnesses)if(input.trustedWitnesses.includes(w.id)&&valid(w.origin))known.add(w.origin);
 const unsupported=ids.length>2||ids.some(id=>!observations.some(m=>m.id===id))||packets.some(p=>p.events.some(e=>e.kind!=='audit'));
 if(unsupported)return {ids,worlds:[],complete:false,reason:'unsupported-environment'};
 const domain=[...known].sort();
 for(let i=0;i<ids.length;i++){
  let name='synthetic:novel_origin_'+i;
  while(domain.includes(name))name+='_x';
  domain.push(name);
 }
 if(domain.length**ids.length>limit)return {ids,worlds:[],complete:false,reason:'environment-limit'};
 const worlds=[];
 function visit(i,assumptions){
  if(i===ids.length){worlds.push({assumptions,assessment:evaluate(input,assumptions)});return;}
  for(const origin of domain)visit(i+1,{...assumptions,[ids[i]]:origin});
 }
 visit(0,{});
 return {ids,domain,worlds,complete:true,reason:'enumerated'};
}
export function summarizeEnvironments(table,resolved={}){
 const abstain=reason=>({assessment:'provenance-undetermined',complete:false,reason,worldCount:0,labels:[],possible:[]});
 if(!table.complete)return abstain(table.reason);
 if(Object.keys(resolved).some(id=>!table.ids.includes(id)||!table.domain.includes(resolved[id])))return abstain('resolution-outside-environments');
 const worlds=table.worlds.filter(w=>Object.entries(resolved).every(([id,o])=>w.assumptions[id]===o));
 if(!worlds.length)return abstain('no-consistent-environment');
 const possible=[...new Set(worlds.map(w=>w.assessment))].sort(),free=table.ids.filter(id=>!Object.hasOwn(resolved,id));
 // Compact sufficient labels: remove assumptions only if all remaining
 // compatible environments yield the same assessment. This is exact in
 // the finite table; it is not a proof about unmodeled sources.
 const labels=[];
 for(const w of worlds){
  let a=Object.fromEntries(free.map(id=>[id,w.assumptions[id]]));
  for(const id of free){
   const smaller={...a};delete smaller[id];
   if(worlds.every(v=>!Object.entries(smaller).every(([k,o])=>v.assumptions[k]===o)||v.assessment===w.assessment))a=smaller;
  }
  if(!labels.some(l=>l.assessment===w.assessment&&JSON.stringify(l.assumptions)===JSON.stringify(a)))labels.push({assessment:w.assessment,assumptions:a});
 }
 const minimal=labels.filter(l=>!labels.some(k=>k!==l&&k.assessment===l.assessment&&Object.keys(k.assumptions).length<Object.keys(l.assumptions).length&&Object.entries(k.assumptions).every(([id,o])=>l.assumptions[id]===o)));
 return {assessment:possible.length===1?possible[0]:'provenance-undetermined',complete:true,reason:possible.length===1?'invariant':'assumption-dependent',worldCount:worlds.length,possible,labels:minimal};
}
export function rawAssessment(input){return evaluate(input);}
export function withheldAssessment(input){return evaluate(input,{},true);}
export function resolvedInput(input,resolved){
 return {...copy(input),ledger:{version:1,records:input.ledger.records.map(r=>Object.hasOwn(resolved,r.reportId)?{...copy(r),status:'verified',origin:resolved[r.reportId]}:copy(r))}};
}
