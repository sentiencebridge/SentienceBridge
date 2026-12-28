// Read-only adjudication of supplied checks. No belief updates or independent fact checking.
// Multiple records from one verifier do not count as independent verification.
export function adjudicateVerification(checks){
 if(!Array.isArray(checks)||checks.length>200)throw new TypeError('Expected bounded verification checks');
 const byMemory=new Map();
 for(const check of checks){
  if(!check||!Number.isInteger(check.memoryIndex)||check.memoryIndex<0||typeof check.verifier!=='string'||!check.verifier.trim()||!['verified','refuted','inconclusive'].includes(check.status))throw new TypeError('Invalid verification check');
  const list=byMemory.get(check.memoryIndex)||[];
  list.push(check);
  byMemory.set(check.memoryIndex,list);
 }
 return [...byMemory.entries()].map(([memoryIndex,items])=>{
  const byVerifier=new Map();
  for(const item of items){
   const statuses=byVerifier.get(item.verifier)||new Set();
   statuses.add(item.status);
   byVerifier.set(item.verifier,statuses);
  }
  const conclusive=[...byVerifier.values()].filter(x=>x.size===1&&!x.has('inconclusive'));
  const positive=conclusive.filter(x=>x.has('verified')).length;
  const negative=conclusive.filter(x=>x.has('refuted')).length;
  const status=positive&&negative?'disputed':positive>=2?'corroborated':negative>=2?'challenged':'insufficient-verification';
  return {memoryIndex,status,independentVerifierLabels:byVerifier.size,positive,negative,caveat:'Verifier labels and independence are supplied, not authenticated. This status must not automatically update beliefs.'};
 });
}
