// Version-bound provenance registry fixture: reject unknown/revoked sources before grouping.
import assert from 'node:assert/strict';
function consensus(reports,registry,revision){
 const groups=new Map();for(const r of reports){const m=registry.get(r.id);if(!m||m.revoked||m.revision!==revision||typeof m.group!=='string'||!m.group)return null;if(groups.has(m.group)&&groups.get(m.group)!==r.value)return null;groups.set(m.group,r.value);}
 const vals=[...groups.values()];return vals.length>=3&&vals.every(v=>v===vals[0])?vals[0]:null;
}
const reports=[{id:'a',value:1},{id:'b',value:1},{id:'c',value:1}],reg=new Map(reports.map(x=>[x.id,{group:x.id,revision:1,revoked:false}]));
assert.equal(consensus(reports,reg,1),1);assert.equal(consensus([...reports,{id:'unknown',value:1}],reg,1),null);assert.equal(consensus(reports,reg,2),null);
let seed=291997;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
for(const condition of ['independent','revoked','shared_known','shared_hidden']){
 let accepted=0,wrong=0;for(let i=0;i<20000;i++){const truth=Math.floor(rng()*5),bad=rng()<.1,wrongValue=(truth+1)%5;
 const registry=new Map(['a','b','c'].map((id,j)=>[id,{group:condition==='shared_known'?'one':id,revision:1,revoked:condition==='revoked'&&j===2}]));
 const rs=['a','b','c'].map(id=>({id,value:(condition==='independent'||condition==='revoked'?rng()<.1:bad)?wrongValue:truth}));
 const c=consensus(rs,registry,1);if(c!==null){accepted++;wrong+=Number(c!==truth);}}
 if(['revoked','shared_known'].includes(condition))assert.equal(accepted,0);
 console.log(JSON.stringify({protocol:'lineage-v29',condition,accepted,wrong,total:20000,authority:false,caveat:'Synthetic host registry; not authenticated provenance, hidden shared origins still unresolved.'}));}
