// Preserve a dependency-aware quorum as a hypothesis, not a verified identity.
// A two-of-three vote cannot distinguish hidden coordination from honest agreement.
import {resolveIndependentDispute} from './cognitive-provenance-dependency.mjs';
export function hypothesizeIdentity(ledger,receipt,directory){
 const candidate=resolveIndependentDispute(ledger,receipt,directory);
 return {version:1,records:candidate.records.map(r=>{
  if(r.reportId!==receipt.reportId||r.resolution?.status!=='quorum')return r;
  return {...r,status:'disputed',origin:null,resolution:{...r.resolution,status:'hypothesis',proposedQuorum:r.origin,quorum:null}};
 })};
}
// A temporary, explicitly hypothetical ledger is never persisted as fact.
export function hypothesisView(ledger){
 return {version:1,records:ledger.records.map(r=>r.resolution?.status==='hypothesis'&&r.status==='disputed'?{...structuredClone(r),status:'verified',origin:r.resolution.proposedQuorum}:structuredClone(r))};
}
