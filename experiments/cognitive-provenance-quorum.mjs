// A third independent synthetic registry can resolve a two-way dispute.
// Quorum assumes at most one faulty registry; collusion is not ruled out.
// Preserve the original receipts and append the resolution in a new ledger.
const VALID=/^synthetic:[a-z0-9_-]{1,80}$/i;
export const REGISTRIES=['registry-a','registry-b','registry-c'];
export function resolveDispute(ledger,receipt){
 if(ledger.version!==1||!receipt||typeof receipt.reportId!=='string'||!Array.isArray(receipt.witnesses))throw Error('Invalid resolution receipt');
 const original=ledger.records.find(r=>r.reportId===receipt.reportId);
 if(!original||original.status!=='disputed'||original.resolution)throw Error('No unresolved dispute');
 const witnesses=[...original.witnesses,...receipt.witnesses];
 const by=new Map();
 for(const w of witnesses){
  if(!REGISTRIES.includes(w.id)||typeof w.origin!=='string'||!VALID.test(w.origin))continue;
  if(!by.has(w.id))by.set(w.id,new Set());
  by.get(w.id).add(w.origin);
 }
 const conflict=[...by.values()].some(s=>s.size!==1);
 const votes=new Map();
 for(const origins of by.values())if(origins.size===1){const o=[...origins][0];votes.set(o,(votes.get(o)||0)+1);}
 const quorum=[...votes].filter(([,n])=>n>=2);
 const accepted=!conflict&&by.size===3&&quorum.length===1;
 const resolution={receipt:structuredClone(receipt),distinctRegistries:by.size,conflict,quorum:accepted?quorum[0][0]:null,status:accepted?'quorum':'unresolved'};
 const updated={...original,status:accepted?'verified':'disputed',origin:resolution.quorum,witnesses:structuredClone(witnesses),resolution};
 return {version:1,records:ledger.records.map(r=>r.reportId===receipt.reportId?updated:structuredClone(r))};
}
