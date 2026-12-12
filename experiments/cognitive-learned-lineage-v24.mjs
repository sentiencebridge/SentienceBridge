import assert from 'node:assert/strict';
let seed=240197;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
function episodes(n,noise,domain){
 const rs=[];for(let i=0;i<n;i++){const mode=i%3,rows=[];for(let j=0;j<32;j++){const truth=Math.floor(rng()*domain);const obs=()=>rng()<noise?(truth+1+Math.floor(rng()*(domain-1)))%domain:truth;const a=obs(),b=mode? a:obs(),c=mode===2?a:obs();rows.push([a,b,c]);}rs.push({mode,rows});}return rs;
}
const rates=r=>[r.rows.filter(x=>x[0]===x[1]).length/32,r.rows.filter(x=>x[0]===x[2]).length/32];
function classify(r,t){const [ab,ac]=rates(r);return ab>=t?(ac>=t?2:1):0;}
const train=episodes(300,.25,5);const thresholds=[.8,.85,.9,.95,1];const t=thresholds.sort((a,b)=>train.filter(r=>classify(r,b)===r.mode).length-train.filter(r=>classify(r,a)===r.mode).length)[0];
for(const [noise,domain] of [[.25,5],[.05,5],[.4,3],[0,5]]){
 const rs=episodes(300,noise,domain);const matrix=Array.from({length:3},()=>[0,0,0]);for(const r of rs)matrix[r.mode][classify(r,t)]++;
 console.log(JSON.stringify({protocol:'cognitive-learned-lineage-v24',threshold:t,noise,domain,matrix,correct:matrix.reduce((s,r,i)=>s+r[i],0),total:rs.length,caveat:'Agreement histories only, perfect copying fixture; common truth can mimic dependence. Classification never authorizes conclusions. Not integrated into planner.'}));
}
assert(thresholds.includes(t));
