import assert from 'node:assert/strict';
import {performance} from 'node:perf_hooks';
import {planCorrelated} from './cognitive-correlated-availability.mjs';
import {planBounded} from './cognitive-leaf-memo-v16.mjs';
let seed=171723;function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
const out={original:{ms:0},optimized:{ms:0,peak:0,keys:0}};let comparisons=0;
for(let i=0;i<90;i++){
 const n=1+i%3,ids=Array.from({length:n},(_,j)=>'r'+j),named=['A','B'];
 const menu=ids.map(id=>({id,cost:rand()*.35,availability:.05+rand()*.9}));
 const worlds=Array.from({length:2+i%13},()=>({p:.01+rand(),assessment:['supported','contested','unknown'][Math.floor(rand()*3)],assumptions:Object.fromEntries(ids.map(id=>[id,['A','B','x','y'][Math.floor(rand()*4)]]))}));
 for(const rho of [0,.37,1])for(let depth=0;depth<=n;depth++){
  let original,optimized;
  for(const arm of (i%2?['original','optimized']:['optimized','original'])){
   const t=performance.now();if(arm==='original')original=planCorrelated(worlds,named,menu,rho,depth);
   else optimized=planBounded(worlds,named,menu,rho,depth,{capacity:128,terminalShortcut:true,skipLeafCache:true});
   out[arm].ms+=performance.now()-t;
  }
  assert.deepEqual(optimized.plan,original);assert(optimized.peak<=128);
  out.optimized.peak=Math.max(out.optimized.peak,optimized.peak);out.optimized.keys+=optimized.keys;comparisons++;
 }
}
console.log(JSON.stringify({protocol:'cognitive-fresh-worlds-v17',roots:90,comparisons,out,caveat:'Fresh synthetic abstract worlds, not canonical evidence case generator or actual real-world accuracy. Exact equivalence to prior planner, not independent proof of optimality. Single runner timing.'}));
