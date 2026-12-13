// Group-level witness agreement: metadata is declared, not inferred.
import assert from 'node:assert/strict';
let seed=281997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
function consensus(items){const groups=new Map();for(const x of items){if(typeof x.group!=='string'||!x.group)return null;let v=groups.get(x.group);if(v!==undefined&&v!==x.value)return null;groups.set(x.group,x.value);}if(groups.size<3)return null;const a=[...groups.values()];return a.every(v=>v===a[0])?a[0]:null;}
assert.equal(consensus([{group:'a',value:1},{group:'a',value:1},{group:'b',value:1}]),null);
assert.equal(consensus([{group:'a',value:1},{group:'b',value:1},{group:'c',value:1}]),1);
for(const condition of ['independent','shared_declared','shared_hidden']){
 let accepted=0,wrong=0;for(let i=0;i<20000;i++){const truth=Math.floor(rng()*5),bad=rng()<.1,wrongValue=(truth+1)%5;const items=Array.from({length:3},(_,j)=>({group:condition==='shared_declared'?'one':String(j),value:(condition==='independent'?rng()<.1:bad)?wrongValue:truth}));const c=consensus(items);if(c!==null){accepted++;wrong+=Number(c!==truth);}}
 if(condition==='shared_declared')assert.equal(accepted,0);
 console.log(JSON.stringify({protocol:'lineage-v28',condition,accepted,wrong,total:20000,authority:false,caveat:'Declared group IDs may be inaccurate; consensus is not verified truth. No planner promotion.'}));}
