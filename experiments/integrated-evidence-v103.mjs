// V103: causal, delayed-label reliability adaptation under synthetic distribution shift.
// The estimate at time t uses only feedback observed strictly before t.
import assert from 'node:assert/strict';
import {revise} from './metacognitive-learning-v71.mjs';
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296;};}
class Reliability{
 constructor(window=128){this.window=window;this.rows=[];}
 update(correct){this.rows.push(Number(correct));if(this.rows.length>this.window)this.rows.shift();}
 estimate(){return (2+this.rows.reduce((a,b)=>a+b,0))/(4+this.rows.length);}
}
for(const seed of [10301,10302,10303]){
 const u=rng(seed),m=new Reliability(),w=new Reliability(),pending=[];let fixed=null;
 const scores={stable:{n:0,static:0,adaptive:0},shift:{n:0,static:0,adaptive:0},recovery:{n:0,static:0,adaptive:0}};
 for(let i=0;i<6144;i++){
  while(pending.length&&pending[0].due<=i){const x=pending.shift();m.update(x.m);w.update(x.w);}
  if(i===1024)fixed=[m.estimate(),w.estimate()];
  const phase=i<2048?'stable':i<4096?'shift':'recovery',truth=u()<.5,ma=phase==='shift'?.55:.85,wa=phase==='shift'?.55:.75;
  const a=u()<ma?truth:!truth,b=u()<wa?truth:!truth;
  const pred=(p,q)=>revise(.5,[{id:'m',group:'eden',report:a,accuracy:p},{id:'w',group:'external',report:b,accuracy:q}]).p;
  if(fixed){const s=scores[phase];s.n++;s.static+=(pred(...fixed)-Number(truth))**2;s.adaptive+=(pred(m.estimate(),w.estimate())-Number(truth))**2;}
  pending.push({due:i+8,m:a===truth,w:b===truth});
 }
 for(const s of Object.values(scores)){s.static/=s.n;s.adaptive/=s.n;}
 assert(scores.shift.adaptive<scores.shift.static);assert(scores.recovery.adaptive<.15);
 console.log(JSON.stringify({protocol:'v103-delayed-label-adaptation',seed,scores,authority:false,caveat:'Synthetic independently scored feedback; no unlabeled shift detection or production authority.'}));
}
