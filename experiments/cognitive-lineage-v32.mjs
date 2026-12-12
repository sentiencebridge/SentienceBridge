// Risk-coverage curve with multiple independent or correlated anchors.
import assert from 'node:assert/strict';
let seed=321997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
for(const scenario of ['ordinary','missing_truth','shared_error','correlated_anchors']){
 const stats=[0,1,2,3].map(required=>({required,accepted:0,wrong:0}));
 for(let i=0;i<20000;i++){const truth=Math.floor(rng()*5),bad=rng()<.1,w=(truth+1)%5;
 const rs=Array.from({length:3},()=>scenario==='missing_truth'?w:(scenario==='shared_error'||scenario==='correlated_anchors'?bad:rng()<.1)?w:truth);
 const anchors=Array.from({length:3},()=>({available:rng()<.95,value:(scenario==='correlated_anchors'?bad:rng()<.02)?w:truth}));
 for(const s of stats){if(rs.every(x=>x===rs[0])&&anchors.slice(0,s.required).every(a=>a.available&&a.value===rs[0])){s.accepted++;s.wrong+=Number(rs[0]!==truth);}}}
 for(let j=1;j<stats.length;j++){assert(stats[j].accepted<=stats[j-1].accepted);assert(stats[j].wrong<=stats[j-1].wrong);}
 console.log(JSON.stringify({protocol:'lineage-v32',scenario,stats,total:20000,authority:false,caveat:'Synthetic known quality and availability; fewer accepted does not necessarily mean lower conditional error; no real provenance or planner promotion.'}));}
