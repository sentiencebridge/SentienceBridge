// Known-truth anchor diagnostic: agreement alone never proves dependence.
import assert from 'node:assert/strict';
let seed=251997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
function episode(mode,noise,copy,domain,n=128){
 const rows=[];for(let i=0;i<n;i++){const truth=Math.floor(rng()*domain),obs=()=>rng()<noise?(truth+1+Math.floor(rng()*(domain-1)))%domain:truth;const a=obs(),b=mode&&rng()<copy?a:obs(),c=mode===2&&rng()<copy?a:obs();rows.push([truth,a,b,c]);}return rows;
}
function evidence(rows,j,alpha=.025){
 let n=0,k=0;const other=rows.filter(r=>r[j]!==r[0]).length; // estimated marginal error
 for(const r of rows){if(r[1]!==r[0]){n++;k+=Number(r[j]===r[1]);}}
 // Conservative toy null: upper bound on any shared-error probability, with
 // Hoeffding bound for marginal error plus conditional match uncertainty.
 if(!n)return 'unknown';
 const upper=Math.min(1,other/rows.length+Math.sqrt(Math.log(1/alpha)/(2*rows.length)));
 const lower=k/n-Math.sqrt(Math.log(1/alpha)/(2*n));
 return lower>upper?'dependence_evidence':'unknown';
}
for(const [noise,copy,domain] of [[.25,1,5],[.05,1,5],[.4,.65,3],[0,1,5]]){
 let fp=0,tp=0,unknown=0,positive=0,negative=0;
 for(let i=0;i<300;i++){const mode=i%3,rows=episode(mode,noise,copy,domain);for(const j of [2,3]){const dependent=mode>=j-1;dependent?positive++:negative++;if(evidence(rows,j)==='dependence_evidence'){dependent?tp++:fp++;}else unknown++;}}
 assert.equal(tp+fp+unknown,600);if(!noise)assert.equal(tp+fp,0);
 console.log(JSON.stringify({protocol:'cognitive-lineage-v25',noise,copy,domain,tp,fp,positive,negative,unknown,caveat:'Synthetic independently verified truth anchors assumed. Marginal bound is conservative under IID fixture, no guarantee under common-cause error or selected anchors; unknown is not independent. No planner authority.'}));
}
