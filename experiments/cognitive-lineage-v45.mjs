// Learn a simple environment risk rule from labeled probes; no oracle scenario at inference.
import assert from 'node:assert/strict';
import {calibrateRules} from './selective-calibration-v40.mjs';
let seed=351997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
function sample(mode){const truth=Math.floor(rng()*5),bad=rng()<.1,w=(truth+1)%5;const rs=Array.from({length:3},()=>mode==='missing'?w:(mode==='ordinary'?rng()<.1:bad)?w:truth);const anchors=Array.from({length:3},()=>({available:rng()<.95,value:(mode==='correlated'?bad:rng()<.02)?w:truth}));return {truth,rs,anchors};}
function accepted(x,k){return x.rs.every(v=>v===x.rs[0])&&x.anchors.slice(0,k).every(a=>a.available&&a.value===x.rs[0]);}
const modes=['ordinary','shared','missing','correlated'];
// Labeled calibration probes are supplied by benchmark, never current test answers.
// Exact one-sided binomial test at target risk 0.05, Bonferroni over four fixed rules.
// Conditional on accepted n, independent identically distributed calibration examples.
function binomialLow(n,x,p=.05){let term=Math.pow(1-p,n),sum=term;for(let j=1;j<=x;j++){term*=((n-j+1)/j)*(p/(1-p));sum+=term;}return sum;}
function calibrate(probes,method){if(method==='exact')return calibrateRules(probes.map(x=>({...x,correct:x.rs[0]===x.truth})),[0,1,2,3].map(k=>x=>accepted(x,k)));for(let k=0;k<=3;k++){const a=probes.filter(x=>accepted(x,k));if(a.length<100)continue;const error=a.filter(x=>x.rs[0]!==x.truth).length/a.length;const upper=error+Math.sqrt(Math.log(4/.05)/(2*a.length));if(method==='exact'?binomialLow(a.length,Math.round(error*a.length))<=.05/4:upper<=.05)return k;}return null;}
// Matched test streams and initial probes for every arm. Delayed labels only after an interval.
for(const replica of [451,452,453]){seed=replica;
const initial=Array.from({length:2000},()=>sample('ordinary'));
const blocks=['ordinary','shared','correlated','missing','ordinary'].map(mode=>({mode,data:Array.from({length:2000},()=>sample(mode))}));
for(const method of ['exact']) for(const interval of [50]) for(const labelEvery of [5]) for(const window of [200]) for(const delay of [200]) for(const maxAge of [600,1000,2000,100000]){
 let k=calibrate(initial.slice(-window),method),history=initial.slice(-window).map((x,i)=>({...x,observed:i-window})),counter=0,queue=[];
 for(const {mode,data} of blocks){
  let a=0,w=0,withheld=0;
  for(const x of data){if(k!==null&&accepted(x,k)){a++;w+=x.rs[0]!==x.truth;}else withheld++;
    counter++;if(counter%labelEvery===0)queue.push({at:counter+delay,x:{...x,observed:counter}});while(queue.length&&queue[0].at<=counter)history.push(queue.shift().x);while(history.length>window||history.length&&counter-history[0].observed>maxAge)history.shift();
    if(interval&&counter%interval===0)k=calibrate(history,method);
  }
  assert.equal(a+withheld,data.length);
  console.log(JSON.stringify({protocol:'lineage-v45',maxAge,delay,labelEvery,replica,method,window,interval,mode,accepted:a,wrong:w,withheld,total:data.length,next:k,authority:false,caveat:'Matched synthetic stream; matched stream and window, fixed sparse labels and history size, delayed labels with expiry based on observation time; initial probes assigned consecutive negative indices; per-calibration confidence only, not simultaneous over time, no guarantees under shift.'}));
 }
}

}
