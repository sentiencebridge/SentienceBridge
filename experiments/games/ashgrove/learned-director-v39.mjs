// Online contextual linear ranker: learns from explicit acceptance/completion feedback.
import {candidates,validate} from './quest-director-v37.mjs';
const kinds=['defend','gather_wood','gather_ore'],key='ashgrove-director-v38',limit=64;
const blank=()=>({version:38,weights:Array.from({length:3},()=>[0,0,0,0]),events:[]});
function checked(x){if(!x||x.version!==38||!Array.isArray(x.weights)||x.weights.length!==3||!x.weights.every(a=>Array.isArray(a)&&a.length===4&&a.every(n=>typeof n==='number'&&Number.isFinite(n)&&Math.abs(n)<=2))||!Array.isArray(x.events)||x.events.length>limit||!x.events.every(e=>e&&kinds.includes(e.kind)&&[0,1].includes(e.outcome)))return blank();return {version:38,weights:x.weights.map(a=>a.slice()),events:x.events.map(e=>({kind:e.kind,outcome:e.outcome}))};}
const context=s=>[1,Math.max(0,Math.min(1,s.player.hp/100)),Math.min(1,s.player.kills/3),Math.min(1,(s.player.wood+s.player.ore)/4)];
export function createLearner(storage){let data=blank();try{const raw=storage?.getItem(key);if(raw&&raw.length<=16000)data=checked(JSON.parse(raw));}catch{}let pending=null;
 function save(){try{storage?.setItem(key,JSON.stringify(data));}catch{}}
 function rank(s){const x=context(s);return candidates(s).map((q,i)=>({q,score:data.weights[kinds.indexOf(q.kind)].reduce((n,v,j)=>n+v*x[j],0)+(q.kind==='defend'?.12:0)-i*.001})).sort((a,b)=>b.score-a.score).map(({q})=>q);}
 return {rank,propose(s){return rank(s)[0]??null;},
 start(s,q){if(!validate(s,q))return false;pending={kind:q.kind,x:context(s)};return true;},
 feedback(kind,outcome){if(!pending||pending.kind!==kind||![0,1].includes(outcome))return false;const row=data.weights[kinds.indexOf(kind)],x=pending.x,p=1/(1+Math.exp(-row.reduce((n,v,j)=>n+v*x[j],0)));for(let i=0;i<4;i++)row[i]=Math.max(-2,Math.min(2,row[i]+.4*(outcome-p)*x[i]));data.events.push({kind,outcome});if(data.events.length>limit)data.events.shift();pending=null;save();return true;},
 cancel(){pending=null;},summary(){return structuredClone(data);},clear(){pending=null;data=blank();save();}};
}
