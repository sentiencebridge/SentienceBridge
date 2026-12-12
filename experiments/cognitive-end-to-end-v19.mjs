import assert from 'node:assert/strict';
import {performance} from 'node:perf_hooks';
import {planCorrelated} from './cognitive-correlated-availability.mjs';
import {planBounded} from './cognitive-leaf-memo-v16.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {buildCanonical} from './cognitive-assumption-canonical.mjs';
import {weightedCanonical} from './cognitive-assumption-joint.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
const models=trainRobust();let seed=191927;function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
const rows=[];function add(worlds,named,menu,root,family){
 for(const rho of [0,.65])for(let depth=0;depth<=menu.length;depth++){
  const a=()=>planCorrelated(worlds,named,menu,rho,depth),b=()=>planBounded(worlds,named,menu,rho,depth,{capacity:128,terminalShortcut:true,skipLeafCache:true}).plan;
  assert.deepEqual(a(),b());
  const selected=()=>depth*worlds.length>=64?b():a();assert.deepEqual(a(),selected());
  const times=[[],[],[]];
  for(let j=0;j<5;j++)for(const k of [j%3,(j+1)%3,(j+2)%3]){const t=performance.now();[a,b,selected][k]();times[k].push(performance.now()-t);}
  const med=x=>x.sort((a,b)=>a-b)[2];
  rows.push({root,family,depth,worlds:worlds.length,n:menu.length,t:times.map(med)});
 }
}
for(const [i,ep] of makeCanonicalCases().entries()){
 const t=buildCanonical(ep.input,{limit:1024}),worlds=weightedCanonical(ep.input,t,models);
 add(worlds,t.named,t.ids.map((id,j)=>({id,cost:[.02,.08,.18][(i+j)%3],availability:[.95,.55,.3][(i+j)%3]})),i,'canonical');
}
for(let i=0;i<90;i++){
 const n=1+i%3,ids=Array.from({length:n},(_,j)=>'r'+j),named=['A','B'],menu=ids.map(id=>({id,cost:rand()*.35,availability:.05+rand()*.9}));
 const worlds=Array.from({length:2+i%13},()=>({p:.01+rand(),assessment:['supported','contested','unknown'][Math.floor(rand()*3)],assumptions:Object.fromEntries(ids.map(id=>[id,['A','B','x','y'][Math.floor(rand()*4)]]))}));
 add(worlds,named,menu,i,'abstract');
}
const sum=(rs,k)=>rs.reduce((s,r)=>s+r.t[k],0);
const stats=rs=>({cases:rs.length,original:sum(rs,0),optimized:sum(rs,1),adaptive:sum(rs,2),ideal:rs.reduce((s,r)=>s+Math.min(r.t[0],r.t[1]),0)});
console.log(JSON.stringify({protocol:'cognitive-end-to-end-v19',all:stats(rows),canonical:stats(rows.filter(r=>r.family==='canonical')),abstract:stats(rows.filter(r=>r.family==='abstract')),caveat:'Fixed V18 rule index 10 (depth times worlds >=64), measured selector overhead, five alternating calls each, new abstract seed but canonical roots reused; one runner and timings exploratory. Exact policy equality.'}));