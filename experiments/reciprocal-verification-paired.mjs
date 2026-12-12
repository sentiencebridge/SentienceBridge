// Paired, stratified cluster bootstrap: all repeated cue/cost variants of
// one root remain together. Intervals are descriptive, not safety guarantees.
import assert from 'node:assert/strict';
export function pairedRoots(rows,base,check,cost){
 const selected=rows.filter(r=>r.checkCost===cost&&(r.arm===base||r.arm===check));
 const keyed=new Map();
 for(const r of selected){
  const k=JSON.stringify([r.root,r.episode,r.cost]);
  const v=keyed.get(k)||{root:r.root};assert(v[r.arm]===undefined);v[r.arm]=r.utility;keyed.set(k,v);
 }
 const groups=new Map();
 for(const r of keyed.values()){
  assert(Number.isFinite(r[base])&&Number.isFinite(r[check]));
  const g=groups.get(r.root)||[];g.push(r[check]-r[base]);groups.set(r.root,g);
 }
 assert(groups.size&&[...groups.values()].every(g=>g.length===4));
 return [...groups.values()].map(g=>g.reduce((s,v)=>s+v,0)/g.length);
}
export function bootstrap(ds,seed=270041,reps=5000){
 assert(ds.length&&ds.every(Number.isFinite)&&reps>=100);
 let state=seed>>>0;const draws=[];
 for(let j=0;j<reps;j++){
  let sum=0;for(let k=0;k<ds.length;k++){state=(Math.imul(state,1664525)+1013904223)>>>0;sum+=ds[Math.floor(state/4294967296*ds.length)];}
  draws.push(sum/ds.length);
 }
 draws.sort((a,b)=>a-b);
 return {roots:ds.length,mean:ds.reduce((a,b)=>a+b,0)/ds.length,positive:ds.filter(d=>d>1e-12).length,negative:ds.filter(d=>d< -1e-12).length,descriptive95:[draws[Math.floor(reps*.025)],draws[Math.floor(reps*.975)-1]]};
}
