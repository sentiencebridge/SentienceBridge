import assert from 'node:assert/strict';
let seed=271997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
function episode(mode,noise,shared,n=256){
 const rows=[];for(let i=0;i<n;i++){const truth=Math.floor(rng()*5),hard=rng()<.25,wrong=(truth+1)%5;
 const obs=()=>rng()<(hard?.95:.02)?wrong:truth;const a=obs(),b=mode==='copy'&&rng()<.8?a:obs();
 const bad=rng()<noise;const anchors=Array.from({length:3},()=> (shared?bad:rng()<noise)?wrong:truth);
 rows.push({a,b,hard,truth,anchors});}return rows;
}
function evidence(rows){if(!rows.length)return false;const bad=rows.filter(r=>r.a!==r.anchor),n=bad.length;if(!n)return false;const k=bad.filter(r=>r.a===r.b).length,other=rows.filter(r=>r.b!==r.anchor).length;return k/n-Math.sqrt(Math.log(80)/(2*n))>other/rows.length+Math.sqrt(Math.log(80)/(2*rows.length));}
for(const mode of ['independent','copy'])for(const shared of [false,true]){
 let single=0,unanimous=0,kept=0,wrong=0;
 for(let i=0;i<300;i++){const rows=episode(mode,.1,shared);const selected=rows.filter(r=>r.anchors.every(x=>x===r.anchors[0])).map(r=>({...r,anchor:r.anchors[0]}));kept+=selected.length;wrong+=selected.filter(r=>r.anchor!==r.truth).length;
 single+=Number([true,false].some(h=>evidence(rows.filter(r=>r.hard===h).map(r=>({...r,anchor:r.anchors[0]})))));
 unanimous+=Number([true,false].some(h=>evidence(selected.filter(r=>r.hard===h))));}
 assert(kept<=76800&&wrong<=kept);
 console.log(JSON.stringify({protocol:'lineage-v27',mode,shared,single,unanimous,kept,wrong,total:300,authority:false,caveat:'Synthetic difficulty and witness independence assumptions; unanimity cannot prove truth.'}));}
