import {observeGardenPattern,verifyGardenPattern} from './garden-pattern-v26.mjs';
export function compareGarden(c,w,j,a,b){
 if(!a||!b||!verifyGardenPattern(c,w,j,{count:a.observation?.count,pattern:a.observation?.pattern},a)||!verifyGardenPattern(c,w,j,{count:b.observation?.count,pattern:b.observation?.pattern},b)||a.observation.count!==b.observation.count||a.evidenceId===b.evidenceId||a.observation.pattern===b.observation.pattern)return null;
 return Object.freeze({status:'available',scope:'synthetic-geometry',count:a.observation.count,patterns:Object.freeze([a.observation.pattern,b.observation.pattern]),moreUniform:a.observation.cvNearest<b.observation.cvNearest?a.observation.pattern:b.observation.cvNearest<a.observation.cvNearest?b.observation.pattern:'tie',spacingDelta:a.observation.cvNearest-b.observation.cvNearest,evidenceIds:Object.freeze([a.evidenceId,b.evidenceId]),authority:false,ingestion:false,claimClass:'geometry-not-beauty-or-biological-proof'})
}
export function compareRequests(c,w,j,a,b){return compareGarden(c,w,j,observeGardenPattern(c,w,j,a),observeGardenPattern(c,w,j,b))}

export function rankPatterns(c,w,j,requests){if(!Array.isArray(requests)||requests.length<3||requests.length>4||new Set(requests.map(x=>x?.pattern)).size!==requests.length||requests.some(x=>!x||x.count!==requests[0].count))return null;const records=requests.map(x=>observeGardenPattern(c,w,j,x));if(records.some((x,i)=>!x||!verifyGardenPattern(c,w,j,requests[i],x)))return null;const rows=records.map(x=>Object.freeze({pattern:x.observation.pattern,cvNearest:x.observation.cvNearest,evidenceId:x.evidenceId})).sort((a,b)=>a.cvNearest-b.cvNearest||a.pattern.localeCompare(b.pattern));return Object.freeze({status:'available',scope:'synthetic-geometry',ranked:Object.freeze(rows),authority:false,ingestion:false})}

export function sweepPatterns(c,w,j,counts,patterns){if(!Array.isArray(counts)||counts.length<2||counts.length>8||new Set(counts).size!==counts.length||!counts.every(x=>Number.isInteger(x)&&x>=2&&x<=144)||!Array.isArray(patterns)||patterns.length<3||patterns.length>4)return null;const rows=counts.slice().sort((a,b)=>a-b).map(count=>({count,result:rankPatterns(c,w,j,patterns.map(pattern=>({count,pattern})))}));if(rows.some(x=>!x.result))return null;return Object.freeze({status:'available',scope:'synthetic-geometry',rows:Object.freeze(rows.map(Object.freeze)),authority:false,ingestion:false})}

export function summarizeSweep(c,w,j,counts,patterns){const s=sweepPatterns(c,w,j,counts,patterns);if(!s)return null;const wins=Object.fromEntries(patterns.slice().sort().map(p=>[p,0]));let ties=0;for(const {result} of s.rows){const a=result.ranked;if(a[0].cvNearest===a[1].cvNearest)ties++;else wins[a[0].pattern]++}return Object.freeze({scope:'synthetic-geometry',counts:s.rows.length,wins:Object.freeze(wins),ties,authority:false,ingestion:false})}

// Report the complete paired distribution, not only the winning pattern.
export function pairedSweep(c,w,j,counts,pair){if(!Array.isArray(counts)||counts.length<2||counts.length>8||new Set(counts).size!==counts.length||!Array.isArray(pair)||pair.length!==2||pair[0]===pair[1])return null;const claims=counts.slice().sort((a,b)=>a-b).map(count=>compareRequests(c,w,j,{count,pattern:pair[0]},{count,pattern:pair[1]}));if(claims.some(x=>!x))return null;const delta=claims.map(x=>x.spacingDelta).sort((a,b)=>a-b),mid=Math.floor(delta.length/2),median=delta.length%2?delta[mid]:(delta[mid-1]+delta[mid])/2;return Object.freeze({scope:'synthetic-geometry',claims:Object.freeze(claims),medianDelta:median,minDelta:delta[0],maxDelta:delta.at(-1),authority:false,ingestion:false})}

export function sweepDirection(c,w,j,counts,pair){
 const r=pairedSweep(c,w,j,counts,pair);if(!r)return null;
 const signs=r.claims.map(x=>Math.sign(x.spacingDelta))
 return Object.freeze({...r,positive:signs.filter(x=>x>0).length,negative:signs.filter(x=>x<0).length,tied:signs.filter(x=>x===0).length})
}