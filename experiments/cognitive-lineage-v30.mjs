// Explicit unknown state under uncertain source lineage; synthetic provenance fixture.
import assert from 'node:assert/strict';
function assess(reports,registry){
 const groups=new Map();for(const r of reports){const m=registry.get(r.id);if(!m||m.revoked||m.status!=='verified'||!m.group)return {status:'unknown'};if(groups.has(m.group)&&groups.get(m.group)!==r.value)return {status:'unknown'};groups.set(m.group,r.value);}
 const a=[...groups.values()];return a.length>=3&&a.every(v=>v===a[0])?{status:'candidate',value:a[0]}:{status:'unknown'};
}
let seed=301997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
for(const condition of ['independent','hidden_shared_unverified','hidden_shared_mislabeled','no_truth_in_candidates']){
 let accepted=0,wrong=0;for(let i=0;i<20000;i++){const truth=Math.floor(rng()*5),bad=rng()<.1,wrongValue=(truth+1)%5;
 const registry=new Map(['a','b','c'].map(id=>[id,{group:id,status:condition==='hidden_shared_unverified'?'unresolved':'verified'}]));
 const rs=['a','b','c'].map(id=>({id,value:condition==='no_truth_in_candidates'?wrongValue:(condition==='independent'?rng()<.1:bad)?wrongValue:truth}));
 const c=assess(rs,registry);if(c.status==='candidate'){accepted++;wrong+=Number(c.value!==truth);}}
 if(condition==='hidden_shared_unverified')assert.equal(accepted,0);
 console.log(JSON.stringify({protocol:'lineage-v30',condition,accepted,wrong,total:20000,authority:false,caveat:'Verified status is a synthetic input, not real authentication; mislabeling and omitted truth remain unsolved.'}));}
