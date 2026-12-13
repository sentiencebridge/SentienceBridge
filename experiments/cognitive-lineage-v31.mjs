// Explicit acquisition of an independent anchor instead of assuming candidate completeness.
import assert from 'node:assert/strict';
let seed=311997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
function candidate(rs,anchor){if(!rs.every(x=>x===rs[0])||!anchor||anchor.status!=='verified'||anchor.value!==rs[0])return 'unknown';return 'candidate';}
for(const scenario of ['ordinary','missing_truth','shared_error','anchor_missing','anchor_correlated']){
 let accepted=0,wrong=0,baseline=0,baselineWrong=0;
 for(let i=0;i<20000;i++){const truth=Math.floor(rng()*5),bad=rng()<.1,wrongValue=(truth+1)%5;
 const rs=Array.from({length:3},()=>scenario==='missing_truth'?wrongValue:(scenario==='shared_error'||scenario==='anchor_correlated'?bad:rng()<.1)?wrongValue:truth);
 const anchor=scenario==='anchor_missing'?null:{status:'verified',value:(scenario==='anchor_correlated'?bad:rng()<.02)?wrongValue:truth};
 if(rs.every(x=>x===rs[0])){baseline++;baselineWrong+=Number(rs[0]!==truth);}
 if(candidate(rs,anchor)==='candidate'){accepted++;wrong+=Number(rs[0]!==truth);}}
 assert(accepted<=baseline&&wrong<=baselineWrong);if(scenario==='anchor_missing')assert.equal(accepted,0);
 console.log(JSON.stringify({protocol:'lineage-v31',scenario,baseline,baselineWrong,accepted,wrong,total:20000,authority:false,caveat:'Synthetic anchor quality and independence, not verified real-world truth; no planner changes.'}));}
