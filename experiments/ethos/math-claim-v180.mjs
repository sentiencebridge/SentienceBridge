// Shape validation of synthetic research claims, not a truth verifier.
export function reviewMathClaim(x){
 if(!x||x.scope!=='synthetic-geometry'||x.claimClass!=='geometry-not-beauty-or-biological-proof'||x.authority!==false||x.ingestion!==false||!Array.isArray(x.evidenceIds)||x.evidenceIds.length!==2||new Set(x.evidenceIds).size!==2||!x.evidenceIds.every(v=>typeof v==='string'&&/^hestia-v26:[0-9a-f]{64}$/.test(v))||!Number.isInteger(x.count)||x.count<2||x.count>144||!Array.isArray(x.patterns)||x.patterns.length!==2||new Set(x.patterns).size!==2||!x.patterns.every(v=>['golden','three_eighths','sqrt2','two_fifths'].includes(v))||!Number.isFinite(x.spacingDelta)||Math.abs(x.spacingDelta)>12)return null;
 const expected=x.spacingDelta<0?x.patterns[0]:x.spacingDelta>0?x.patterns[1]:'tie';if(x.moreUniform!==expected)return null;
 return Object.freeze({status:'requires-independent-verification',authority:false,ingestion:false,scope:'synthetic-geometry'})
}

// Match the entire detached claim against independently re-derived observations supplied by a trusted reviewer.
export function compareRecomputed(claim,recomputed){if(!reviewMathClaim(claim)||!reviewMathClaim(recomputed))return null;for(const k of ['count','spacingDelta','moreUniform','scope','claimClass'])if(claim[k]!==recomputed[k])return null;for(const k of ['patterns','evidenceIds'])if(claim[k].some((v,i)=>v!==recomputed[k][i]))return null;return Object.freeze({status:'matches-recomputed-record',authority:false,ingestion:false,requiresTrustedRecomputation:true})}

// The reviewer may receive a reversed comparison; reverse evidence and sign together, never independently.
export function compareUnordered(claim,recomputed){const direct=compareRecomputed(claim,recomputed);if(direct)return direct;if(!reviewMathClaim(recomputed))return null;return compareRecomputed(claim,{...recomputed,patterns:recomputed.patterns.slice().reverse(),evidenceIds:recomputed.evidenceIds.slice().reverse(),spacingDelta:-recomputed.spacingDelta})}

// Require multiple distinct evidence pairs from separate specimen counts.
export function reviewComparisonBatch(claims,recomputed){if(!Array.isArray(claims)||!Array.isArray(recomputed)||claims.length<2||claims.length>8||claims.length!==recomputed.length)return null;const ids=new Set(),counts=new Set();for(let i=0;i<claims.length;i++){const x=claims[i];if(!compareUnordered(x,recomputed[i])||counts.has(x.count)||x.evidenceIds.some(k=>ids.has(k)))return null;counts.add(x.count);x.evidenceIds.forEach(k=>ids.add(k))}return Object.freeze({status:'batch-matches-recomputed-records',count:claims.length,authority:false,ingestion:false,requiresTrustedRecomputation:true})}

// Recomputed evidence can arrive in a different order. Match by unique specimen count, not array position.
export function reviewUnorderedBatch(claims,recomputed){if(!Array.isArray(claims)||!Array.isArray(recomputed)||claims.length!==recomputed.length||claims.length<2||claims.length>8||recomputed.some(x=>!reviewMathClaim(x)))return null;const byCount=new Map(recomputed.map(x=>[x.count,x]));if(byCount.size!==recomputed.length)return null;return reviewComparisonBatch(claims,claims.map(x=>byCount.get(x?.count)))}

export function reviewExpectedCounts(claims,records,counts){
 if(!Array.isArray(counts)||!Array.isArray(claims)||counts.length!==claims.length||new Set(counts).size!==counts.length||!counts.every(n=>Number.isInteger(n)&&claims.some(x=>x?.count===n)))return null;
 return reviewUnorderedBatch(claims,records)
}