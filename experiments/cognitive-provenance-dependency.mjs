// Dependency-aware quorum. Domain metadata must be delivered by the
// separately designated synthetic registry directory, not a voting witness.
// A directory can be incomplete or wrong; this is not real authentication.
import {resolveDispute,REGISTRIES} from './cognitive-provenance-quorum.mjs';
export function resolveIndependentDispute(ledger,receipt,directory){
 const candidate=resolveDispute(ledger,receipt);
 const row=candidate.records.find(r=>r.reportId===receipt.reportId);
 if(row.resolution.status!=='quorum')return candidate;
 const valid=directory?.provider==='synthetic:dependency_directory'&&Array.isArray(directory.entries);
 const byRegistry=new Map();
 if(valid)for(const e of directory.entries){
  if(!REGISTRIES.includes(e.registry)||typeof e.domain!=='string'||!/^domain_[a-z0-9_]{1,64}$/.test(e.domain))continue;
  if(!byRegistry.has(e.registry))byRegistry.set(e.registry,new Set());
  byRegistry.get(e.registry).add(e.domain);
 }
 const complete=REGISTRIES.every(id=>byRegistry.get(id)?.size===1);
 const domains=new Map();
 if(complete)for(const w of row.witnesses){
  if(!REGISTRIES.includes(w.id))continue;
  const domain=[...byRegistry.get(w.id)][0];
  if(!domains.has(domain))domains.set(domain,new Set());
  domains.get(domain).add(w.origin);
 }
 const supporting=[...domains].filter(([,claims])=>claims.size===1&&claims.has(row.origin)).map(([id])=>id);
 const accepted=complete&&supporting.length>=2;
 const dependency={directory:structuredClone(directory??null),complete,supportingDomains:supporting,reason:accepted?'distinct-supporting-domains':complete?'insufficient-independent-support':'missing-or-conflicting-directory'};
 const updated={...row,status:accepted?'verified':'disputed',origin:accepted?row.origin:null,
  resolution:{...row.resolution,proposedQuorum:row.origin,quorum:accepted?row.origin:null,status:accepted?'quorum':'unresolved',dependency}};
 return {version:1,records:candidate.records.map(r=>r.reportId===row.reportId?updated:r)};
}
