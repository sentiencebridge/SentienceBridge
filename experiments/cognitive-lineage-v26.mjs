// Distinguish shared errors from proof of copying; challenge V25 with common item difficulty.
import assert from 'node:assert/strict';
let seed=261997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
function episode(mode,anchorNoise,n=256){
 const rows=[];for(let i=0;i<n;i++){const truth=Math.floor(rng()*5),hard=rng()<.25,wrong=(truth+1)%5;
 const obs=()=>rng()<(hard?.95:.02)?wrong:truth;
 const a=obs(),b=mode==='copy'&&rng()<.8?a:obs();
 const anchor=rng()<anchorNoise?wrong:truth;rows.push({anchor,a,b,hard});}return rows;
}
function evidence(rows,alpha=.0125){
 const aWrong=rows.filter(r=>r.a!==r.anchor),n=aWrong.length;
 if(!n||!rows.length)return false;
 const k=aWrong.filter(r=>r.a===r.b).length,other=rows.filter(r=>r.b!==r.anchor).length;
 return k/n-Math.sqrt(Math.log(1/alpha)/(2*n))>other/rows.length+Math.sqrt(Math.log(1/alpha)/(2*rows.length));
}
for(const mode of ['independent_given_difficulty','copy'])for(const anchorNoise of [0,.1]){
 let pooled=0,stratified=0;
 for(let i=0;i<300;i++){const rows=episode(mode,anchorNoise);pooled+=Number(evidence(rows));stratified+=Number([true,false].some(h=>evidence(rows.filter(r=>r.hard===h))));}
 assert(pooled<=300&&stratified<=300);
 console.log(JSON.stringify({protocol:'cognitive-lineage-v26',mode,anchorNoise,pooled,stratified,total:300,classification:'shared_error_association_or_unknown',authority:false,caveat:'Observed item difficulty is synthetic oracle metadata. Conditional association cannot prove direct copying; hidden confounding and anchor errors remain. No planner integration.'}));
}
