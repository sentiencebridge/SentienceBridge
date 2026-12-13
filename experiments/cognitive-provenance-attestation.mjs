// Synthetic independent provenance attestations. Trust is explicit, not a
// claim of cryptographic authentication. Never trust a self-declared witness.
const validOrigin=x=>typeof x==='string'&&/^synthetic:[a-z0-9_-]{1,80}$/i.test(x);
export const emptyAttestations=()=>({version:1,records:[]});
export function addAttestation(ledger,record,{trustedWitnesses}){
 if(ledger.version!==1||!Array.isArray(trustedWitnesses)||!record||typeof record.reportId!=='string'||!Array.isArray(record.witnesses)||ledger.records.some(r=>r.reportId===record.reportId))throw Error('Invalid or duplicate attestation');
 const accepted=record.witnesses.filter(w=>trustedWitnesses.includes(w.id)&&validOrigin(w.origin));
 const byWitness=new Map();
 for(const w of accepted){
  if(!byWitness.has(w.id))byWitness.set(w.id,new Set());
  byWitness.get(w.id).add(w.origin);
 }
 const origins=new Set(accepted.map(w=>w.origin));
 const verified=byWitness.size>=2&&origins.size===1&&[...byWitness.values()].every(s=>s.size===1);
 const entry={reportId:record.reportId,witnesses:structuredClone(record.witnesses),status:verified?'verified':origins.size>1?'disputed':'insufficient',origin:verified?[...origins][0]:null};
 return {version:1,records:[...ledger.records,entry]};
}
export function correctedObservation(m,ledger){
 const entry=ledger.records.find(x=>x.reportId===m.id&&x.status==='verified');
 return entry?{...m,origin:entry.origin}:{...m};
}
export function verificationFeatures(descriptor,state,report,ledger,left){
 const m=state.memory.find(x=>x.id===descriptor.reportId);
 const checked=ledger.records.some(x=>x.reportId===descriptor.reportId);
 const active=!!m&&report.claim.activeMemoryIds.includes(m.id);
 const origin=m?.origin||m?.source;
 const sameOrigin=m?state.memory.filter(x=>x.id!==m.id&&(x.origin||x.source)===origin).length:0;
 const audit=report.claim.sourceEstimates.find(x=>x.origin===origin);
 const excluded=!!m&&report.claim.excluded.some(x=>x.id===m.id);
 return {left,acquired:!!m,checked,active,excluded,shared:sameOrigin>0,audited:!!audit,assessment:report.claim.assessment};
}
// Risk rule is predeclared, not tuned on evaluation. Avoid verification
// of never-acquired reports and reserve scarce queries for live evidence.
export function verificationScore(f){
 if(!f.acquired||f.checked)return -Infinity;
 return (f.shared?4:0)+(f.excluded?4:0)+(f.audited?1:0)+(f.active?1:0)+
 (['provisionally-supported','provisionally-rejected'].includes(f.assessment)?2:0)+(f.assessment==='contested'?1:0);
}
