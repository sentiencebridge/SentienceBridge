import assert from 'node:assert/strict';
import {performance} from 'node:perf_hooks';
import {planCorrelated} from './cognitive-correlated-availability.mjs';
import {planBounded} from './cognitive-leaf-memo-v16.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {buildCanonical} from './cognitive-assumption-canonical.mjs';
import {weightedCanonical} from './cognitive-assumption-joint.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
const models=trainRobust();let seed=181823;function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
const rows=[];function add(worlds,named,menu,root,family){
 for(const rho of [0,.65])for(let depth=0;depth<=menu.length;depth++){
  const a=()=>planCorrelated(worlds,named,menu,rho,depth),b=()=>planBounded(worlds,named,menu,rho,depth,{capacity:128,terminalShortcut:true,skipLeafCache:true}).plan;
  assert.deepEqual(a(),b());
  const times=[[],[]];
  for(let j=0;j<3;j++)for(const k of (j%2?[1,0]:[0,1])){const t=performance.now();(k?b:a)();times[k].push(performance.now()-t);}
  const med=x=>x.sort((a,b)=>a-b)[1];
  rows.push({root,family,depth,worlds:worlds.length,n:menu.length,t:[med(times[0]),med(times[1])]});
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
const train=rows.filter(r=>r.root%3!==0),test=rows.filter(r=>r.root%3===0);
const rules=[()=>0,()=>1,...[4,8,16,32,64,128].flatMap(c=>[r=>+(r.depth*r.worlds>=c),r=>+(r.depth>=2&&r.worlds>=c)])];
const cost=(rs,rule)=>rs.reduce((s,r)=>s+r.t[rule(r)],0);
const choice=rules.map((r,i)=>[cost(train,r),i]).sort((a,b)=>a[0]-b[0])[0][1];
console.log(JSON.stringify({protocol:'cognitive-selection-v18',train:train.length,test:test.length,ruleIndex:choice,original:cost(test,rules[0]),optimized:cost(test,rules[1]),selected:cost(test,rules[choice]),oracle: test.reduce((s,r)=>s+Math.min(...r.t),0),optimizedSelections:test.filter(r=>rules[choice](r)===1).length,caveat:'Root-disjoint timing split within two synthetic families; median three calls on one CPU, retrospective timing estimate excludes selector overhead. All plans exact equal; no production.'}));
