// Calibrate selective rule on one distribution; explicitly evaluate distribution shift.
import assert from 'node:assert/strict';
let seed=331997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
function run(scenario,n){const stats=[0,1,2,3].map(required=>({required,accepted:0,wrong:0}));for(let i=0;i<n;i++){const truth=Math.floor(rng()*5),bad=rng()<.1,w=(truth+1)%5;const rs=Array.from({length:3},()=>scenario==='missing_truth'?w:(scenario==='ordinary'?rng()<.1:bad)?w:truth);const anchors=Array.from({length:3},()=>({available:rng()<.95,value:(scenario==='correlated'?bad:rng()<.02)?w:truth}));for(const s of stats){if(rs.every(x=>x===rs[0])&&anchors.slice(0,s.required).every(a=>a.available&&a.value===rs[0])){s.accepted++;s.wrong+=Number(rs[0]!==truth);}}}return stats;}
const calibration=run('shared',20000);
// Union-bound Hoeffding upper bound across four fixed rules, conditional on accepted sample size.
const upper=s=>s.accepted?s.wrong/s.accepted+Math.sqrt(Math.log(4/.05)/(2*s.accepted)):1;
const eligible=calibration.filter(s=>upper(s)<=.015);const choice=eligible.sort((a,b)=>b.accepted-a.accepted)[0]?.required??null;
assert(choice!==null);console.log(JSON.stringify({protocol:'lineage-v33',calibration,choice,target:.015,calibrationUpper:upper(calibration[choice]),authority:false}));
for(const scenario of ['ordinary','shared','missing_truth','correlated']){const r=run(scenario,20000)[choice];console.log(JSON.stringify({protocol:'lineage-v33',scenario,choice,...r,conditionalError:r.accepted?r.wrong/r.accepted:null,total:20000,authority:false,caveat:'Calibration bound assumes same distribution and independent trials. Shift invalidates it; no real evidence or planner promotion.'}));}
