// Learn a simple environment risk rule from labeled probes; no oracle scenario at inference.
import assert from 'node:assert/strict';
let seed=351997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
function sample(mode){const truth=Math.floor(rng()*5),bad=rng()<.1,w=(truth+1)%5;const rs=Array.from({length:3},()=>mode==='missing'?w:(mode==='ordinary'?rng()<.1:bad)?w:truth);const anchors=Array.from({length:3},()=>({available:rng()<.95,value:(mode==='correlated'?bad:rng()<.02)?w:truth}));return {truth,rs,anchors};}
function accepted(x,k){return x.rs.every(v=>v===x.rs[0])&&x.anchors.slice(0,k).every(a=>a.available&&a.value===x.rs[0]);}
const modes=['ordinary','shared','missing','correlated'];
// Labeled calibration probes are supplied by benchmark, never current test answers.
function calibrate(probes){for(let k=0;k<=3;k++){const a=probes.filter(x=>accepted(x,k));if(a.length<100)continue;const error=a.filter(x=>x.rs[0]!==x.truth).length/a.length;const upper=error+Math.sqrt(Math.log(4/.05)/(2*a.length));if(upper<=.05)return k;}return null;}
// Fixed blocks with delayed labels. No access to current block labels until evaluation ends.
for(const arm of ['frozen','rolling']){
 let k=calibrate(Array.from({length:2000},()=>sample('ordinary')));
 for(const [block,mode] of ['ordinary','shared','correlated','missing','ordinary'].entries()){
  const data=Array.from({length:2000},()=>sample(mode));let a=0,w=0;
  for(const x of data)if(k!==null&&accepted(x,k)){a++;w+=x.rs[0]!==x.truth;}
  const next=calibrate(data);
  console.log(JSON.stringify({protocol:'lineage-v36',arm,block,mode,required:k,accepted:a,wrong:w,next,total:data.length,authority:false,caveat:'Full labels delivered after each block. No protection guarantee for first shifted block.'}));
  if(arm==='rolling')k=next;
 }
}
