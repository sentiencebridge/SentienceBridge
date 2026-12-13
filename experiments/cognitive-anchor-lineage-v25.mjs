import assert from 'node:assert/strict';
let seed=250197;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
function classify(rows,noise,domain){
 // A single observed disagreement rules out perfect copying, not partial copying.
 const known=rows.filter(x=>x[3]),bad=known.filter(([a,b,t])=>a!==t),same=bad.filter(([a,b])=>a===b).length;
 const different=known.filter(([a,b])=>a!==b).length;
 const p=Math.pow(noise/(domain-1),same);
 if(same>=2&&same===bad.length&&different===0&&p<=.01)return 'copy_suspected';
 if(different>=2)return 'not_perfect_copy';
 return 'unknown';
}
for(const noise of [.25,.05,0])for(const copy of [0,.5,1])for(const anchor of [.25,1]){
 let counts={copy_suspected:0,not_perfect_copy:0,unknown:0},naive=0;
 for(let i=0;i<300;i++){
  const rows=[];for(let j=0;j<64;j++){const t=Math.floor(rng()*5);const obs=()=>rng()<noise?(t+1+Math.floor(rng()*4))%5:t;const a=obs(),b=rng()<copy?a:obs();rows.push([a,b,t,rng()<anchor]);}
  counts[classify(rows,noise,5)]++;naive+=Number(rows.filter(([a,b])=>a===b).length>=.8*rows.length);
 }
 assert.equal(Object.values(counts).reduce((a,b)=>a+b,0),300);
 console.log(JSON.stringify({protocol:'cognitive-anchor-lineage-v25',noise,copy,anchor,counts,naive_copy:naive,total:300,caveat:'Known synthetic error rate and randomly revealed truthful anchors. Shared rare false values support suspicion, not proof of copying. Disagreement only excludes perfect copying. No planner authority.'}));
}
