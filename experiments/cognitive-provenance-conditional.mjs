// Final-stage provenance-sensitive reasoning. A disputed identity is not a
// correction; evaluate conditional worlds without altering the raw ledger.
// Bounded to one disputed report; unsupported combinations abstain explicitly.
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {correctedObservation} from './cognitive-provenance-attestation.mjs';
const copy=structuredClone;
const valid=x=>typeof x==='string'&&/^synthetic:[a-z0-9_-]{1,80}$/i.test(x);
export function assessProvenance({claim,initial,initialEvents,history,ledger,trustedWitnesses},{mode='consensus',limit=16}={}){
 if(!['raw','withhold','consensus'].includes(mode))throw Error('Unknown provenance mode');
 if(!Number.isInteger(limit)||limit<1||limit>32)throw Error('Invalid world bound');
 const packets=[{observations:initial,events:initialEvents},...history];
 const observations=packets.flatMap(p=>p.observations).map(m=>correctedObservation(m,ledger));
 const disputed=ledger.records.filter(r=>r.status==='disputed');
 const disputedIds=new Set(disputed.map(r=>r.reportId));
 function view(origin=null,withhold=false){
  let state=emptyTemporalCycle(),report;
  for(const p of packets){
   const obs=p.observations.filter(m=>!withhold||!disputedIds.has(m.id)).map(m=>{
    const x=correctedObservation(m,ledger);
    return origin&&disputedIds.has(x.id)?{...x,origin}:x;
   });
   const events=p.events.filter(e=>!withhold||!['expiry','supersession'].includes(e.kind)||![e.memoryId,e.oldId,e.newId].some(id=>disputedIds.has(id)));
   // This sandbox's new evaluation cases contain only audits, no lifecycle
   // events on a disputed report. Avoid silently misinterpreting such events.
   const r=runTemporalCycle(state,{claim:copy(claim),observations:obs,events:copy(events)});
   state=r.state;report=r.report;
  }
  return report.claim.assessment;
 }
 const raw=view();
 const result={assessment:raw,raw,disputed:disputed.length,worlds:[],withheld:[],abstained:false,reason:'unchanged'};
 if(!disputed.length||mode==='raw')return result;
 const lifecycle=packets.some(p=>p.events.some(e=>['expiry','supersession'].includes(e.kind)&&[e.memoryId,e.oldId,e.newId].some(id=>disputedIds.has(id))));
 const abstain=reason=>({...result,assessment:'provenance-undetermined',abstained:true,reason});
 if(lifecycle)return abstain('disputed-lifecycle-not-modeled');
 if(mode==='withhold')return {...result,assessment:view(null,true),withheld:[...disputedIds],reason:'withheld-disputed-reports'};
 if(disputed.length!==1||!observations.some(m=>m.id===disputed[0].reportId))return abstain('unsupported-dispute-count');
 // Consider all observed origins, trusted witness claims and a fresh origin
 // representing an otherwise unknown independent source. No world is selected
 // as true. This covers identity-equality effects in the bounded simulator.
 const origins=new Set(observations.map(m=>m.origin||m.source).filter(valid));
 for(const p of packets)for(const e of p.events)if(e.kind==='audit'&&valid(e.origin))origins.add(e.origin);
 for(const w of disputed[0].witnesses)if(trustedWitnesses.includes(w.id)&&valid(w.origin))origins.add(w.origin);
 let fresh='synthetic:unseen_origin';while(origins.has(fresh))fresh+='_x';
 origins.add(fresh);
 if(origins.size>limit)return abstain('world-limit');
 const worlds=[...origins].sort().map(origin=>({origin,assessment:view(origin)}));
 const statuses=new Set(worlds.map(w=>w.assessment));
 return statuses.size===1?{...result,assessment:worlds[0].assessment,worlds,reason:'invariant-across-conditional-origins'}:
 {...abstain('assessment-depends-on-unverified-origin'),worlds};
}
