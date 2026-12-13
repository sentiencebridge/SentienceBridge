// Explicit external verification records; never infer truth from metadata or source labels.
const statuses=new Set(['verified','refuted','inconclusive']);
export function assessExternalVerification(memories,checks=[]){
 if(!Array.isArray(memories)||memories.length>200||!Array.isArray(checks)||checks.length>200)throw new TypeError('Expected bounded evidence and verification checks');
 const ids=new Set();
 const verifiedChecks=checks.map(check=>{
  if(!check||typeof check.id!=='string'||!/^[a-z][a-z0-9_-]{1,63}$/.test(check.id)||ids.has(check.id))throw new TypeError('Invalid or duplicate verification id');
  ids.add(check.id);
  if(!Number.isInteger(check.memoryIndex)||check.memoryIndex<0||check.memoryIndex>=memories.length)throw new TypeError('Invalid evidence reference');
  if(!statuses.has(check.status)||typeof check.verifier!=='string'||!check.verifier.trim()||typeof check.method!=='string'||!check.method.trim())throw new TypeError('Verification requires status, verifier, and method');
  return {id:check.id,memoryIndex:check.memoryIndex,status:check.status,verifier:check.verifier,method:check.method};
 });
 return {checks:verifiedChecks,unverifiedCount:memories.length-new Set(verifiedChecks.map(x=>x.memoryIndex)).size,caveat:'Statuses are supplied by external verifiers, not independently validated by this function. Conflicting checks require review; no automatic truth or trust score is assigned.'};
}
