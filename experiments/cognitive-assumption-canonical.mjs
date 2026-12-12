// Canonical equality-pattern worlds: anonymous origin names are interchangeable
// unless they occur in observable evidence, audits or trusted witness claims.
// Separate API: these worlds are NOT equiprobable and must not be handed to
// the existing Cartesian-product probability planner.
import {rawAssessment,resolvedInput,summarizeEnvironments} from './cognitive-assumption-environments.mjs';
import {correctedObservation} from './cognitive-provenance-attestation.mjs';
const valid=x=>typeof x==='string'&&/^synthetic:[a-z0-9_-]{1,80}$/i.test(x);
export function buildCanonical(input,{limit=512}={}){
 if(!Number.isInteger(limit)||limit<1||limit>1024)throw Error('Invalid limit');
 const packets=[{observations:input.initial,events:input.initialEvents},...input.history];
 const ids=input.ledger.records.filter(r=>r.status==='disputed').map(r=>r.reportId).sort();
 const obs=packets.flatMap(p=>p.observations).map(m=>correctedObservation(m,input.ledger));
 const fail=reason=>({ids,worlds:[],complete:false,reason});
 if(ids.length>3||new Set(ids).size!==ids.length||ids.some(id=>!obs.some(m=>m.id===id))||packets.some(p=>p.events.some(e=>e.kind!=='audit')))return fail('unsupported-environment');
 const known=new Set(obs.map(m=>m.origin||m.source).filter(valid));
 for(const p of packets)for(const e of p.events)if(valid(e.origin))known.add(e.origin);
 for(const r of input.ledger.records.filter(r=>r.status==='disputed'))for(const w of r.witnesses)if(input.trustedWitnesses.includes(w.id)&&valid(w.origin))known.add(w.origin);
 const named=[...known].sort(),slots=[];
 for(let i=0;i<ids.length;i++){let s='synthetic:canonical_novel_'+i;while(known.has(s)||slots.includes(s))s+='_x';slots.push(s);}
 const assignments=[];
 let overflow=false;
 function visit(i,a,used){
  if(overflow)return;
  if(i===ids.length){if(assignments.length>=limit){overflow=true;return;}assignments.push(a);return;}
  for(const origin of [...named,...slots.slice(0,used+1)]){
   visit(i+1,{...a,[ids[i]]:origin},used+Number(origin===slots[used]));
   if(overflow)return;
  }
 }
 visit(0,{},0);
 if(overflow)return fail('environment-limit');
 const worlds=assignments.map(assumptions=>({assumptions,assessment:rawAssessment(resolvedInput(input,assumptions))}));
 return {ids,named,slots,domain:[...named,...slots],worlds,complete:true,reason:'canonical-enumeration',cartesianCount:(named.length+slots.length)**ids.length};
}
export function canonicalAssignment(table,actual){
 if(!table.complete||table.ids.some(id=>!Object.hasOwn(actual,id)||!valid(actual[id])))throw Error('Invalid assignment');
 const aliases=new Map(),mapped={};
 for(const id of table.ids){
  const origin=actual[id];
  if(table.named.includes(origin))mapped[id]=origin;
  else {if(!aliases.has(origin))aliases.set(origin,table.slots[aliases.size]);mapped[id]=aliases.get(origin);}
 }
 return mapped;
}
// No filtering on literal identity resolution: rebuild from the externally
// corrected input, so equalities to newly named identities are preserved.
export function summarizeCanonical(table){return summarizeEnvironments(table);}
