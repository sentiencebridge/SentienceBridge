// V102: fit reliability on disjoint synthetic observations and stress-test noisy witnesses.
// No real-world authority; source identity and generated labels are supplied by the fixture.
import assert from 'node:assert/strict';
import {revise} from './metacognitive-learning-v71.mjs';
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};}
function fixture(seed,n,m,w){const u=rng(seed);return Array.from({length:n},()=>{const truth=u()<.5;return {truth,m:u()<m?truth:!truth,w:u()<w?truth:!truth};});}
function fit(rows,key){return (1+rows.filter(r=>r[key]===r.truth).length)/(2+rows.length);}
function evaluate(rows,ma,wa,threshold){let accepted=0,wrong=0,brier=0;for(const r of rows){
 const a={id:'memory',group:'eden',report:r.m,accuracy:ma},b={id:'witness',group:'independent',report:r.w,accuracy:wa};
 const one=revise(.5,[a,b]),dup=revise(.5,[a,{...a,id:'copy'},b]);assert.equal(one.p,dup.p);assert.equal(one.authority,false);
 brier+=(one.p-Number(r.truth))**2;
 if(Math.max(one.p,1-one.p)>=threshold){accepted++;wrong+=Number((one.p>=.5)!==r.truth);}
 }return {n:rows.length,accepted,wrong,coverage:accepted/rows.length,risk:accepted?wrong/accepted:null,brier:brier/rows.length};}
for(const seed of [10201,10202,10203]){const train=fixture(seed,2048,.85,.75),test=fixture(seed+10000,2048,.85,.75),shift=fixture(seed+20000,2048,.55,.55);
 const ma=fit(train,'m'),wa=fit(train,'w');
 const scores=[.5,.7,.8,.9,.95].map(t=>({threshold:t,heldout:evaluate(test,ma,wa,t),shift:evaluate(shift,ma,wa,t)}));
 assert(scores.every((s,i)=>!i||s.heldout.coverage<=scores[i-1].heldout.coverage));
 assert(scores[0].heldout.brier<.25);assert(scores[0].shift.brier>scores[0].heldout.brier);
 console.log(JSON.stringify({protocol:'v102-noisy-witness',seed,ma,wa,scores,authority:false,caveat:'Simulated binary reports; no real independent sensor; thresholds evaluated, not selected on test data.'}));
}
