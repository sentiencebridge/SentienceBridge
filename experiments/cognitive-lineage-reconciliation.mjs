// Append-only provenance reconciliation from acquired packets only.
// A descriptor mismatch is not a license to relabel other leads as verified.
import {unknownLineage} from './cognitive-uncertain-lineage.mjs';
export const emptyLineage=()=>({version:1,records:[]});
export function observedOrigins(descriptor,packet){
 if(descriptor.kind==='report')return [...new Set(packet.observations.map(m=>m.origin||m.source).filter(Boolean))].sort();
 if(descriptor.kind==='audit')return [...new Set(packet.events.filter(e=>e.kind==='audit').map(e=>e.origin).filter(Boolean))].sort();
 return [];
}
export function reconcileAcquired(ledger,descriptor,packet){
 if(ledger.version!==1||ledger.records.some(r=>r.id===descriptor.id))throw Error('Invalid or duplicate acquisition');
 const origins=observedOrigins(descriptor,packet);
 const declared=descriptor.origin??null;
 const status=origins.length!==1?'unresolved':unknownLineage(descriptor)||!declared?'resolved-missing':origins[0]===declared?'confirmed':'mismatch';
 const record={id:descriptor.id,kind:descriptor.kind,declared,observed:origins,status,
 corrected:origins.length===1?origins[0]:null};
 return {version:1,records:[...ledger.records,record]};
}
// A mismatch provides evidence that the catalog is unreliable. Quarantine
// potentially affected unacquired descriptors, never assert an inferred origin.
export function quarantineMenu(descriptors,ledger,{scope='local'}={}){
 if(!['local','global','none'].includes(scope))throw Error('Invalid scope');
 const mismatches=ledger.records.filter(r=>r.status==='mismatch');
 const implicated=new Set(mismatches.flatMap(r=>[r.declared,r.corrected]));
 return descriptors.map(d=>{
  if(scope==='none'||!['report','audit'].includes(d.kind)||d.topic!=='target'||unknownLineage(d))return {...d};
  if(!mismatches.length||scope==='local'&&!implicated.has(d.origin))return {...d};
  return {...d,declaredOrigin:d.origin,origin:'synthetic:unresolved_descriptor_'+d.id,lineageStatus:'unknown',quarantined:true};
 });
}
