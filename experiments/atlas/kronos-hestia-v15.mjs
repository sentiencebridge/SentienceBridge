import {readFileSync} from 'node:fs';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import assert from 'node:assert/strict';
const root=resolve(process.argv[2],'experiments/hestia');const {createHestia}=await import(pathToFileURL(resolve(root,'runtime.mjs')));const {experienceRecords}=await import(pathToFileURL(resolve(root,'experience-v11.mjs')));
const c=JSON.parse(readFileSync(resolve(root,'concepts.json'))),w=JSON.parse(readFileSync(resolve(root,'world.json')));
const colors=['gold','blue','green','violet','white','red'],shapes=['circle','square','triangle'],ord=['first','second','third','fourth','fifth','sixth'];
function make(seed,n,held){let state=seed;const pick=n=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return Math.floor(state/4294967296*n)};let rows=[];
 for(let i=0;i<n;i++){const h=createHestia(c,w);const events=[];for(let k=0;k<6;k++){h.act({type:'return'});const art=k%2===i%2;if(art){assert(h.act({type:'move',target:'studio'}).ok);let a=pick(6),b=pick(3);while(((a+b)%3===0)!==held){a=pick(6);b=pick(3)}assert(h.act({type:'create',color:colors[a],shape:shapes[b]}).ok)}else{assert(h.act({type:'move',target:'garden'}).ok);for(let z=0,m=pick(6);z<m;z++)h.act({type:'rest'});assert(h.act({type:'observe'}).ok)}}
 const p=experienceRecords(c,w,h.exportJournal());assert.equal(p.records.length,6);for(const e of p.records){if(e.domain==='studio')events.push([0,colors.indexOf(e.properties.color),shapes.indexOf(e.properties.shape),0]);else events.push([1,0,0,e.properties.daylight/25])}
 const idx=pick(6),e=events[idx],prop=e[0]===0?pick(2):2,answer=prop===0?e[1]:prop===1?6+e[2]:9+e[3],property=['color','shape','daylight'][prop],o=ord[idx],q=held?'tell me the '+property+' of the '+o+' observation':'what was the '+property+' at the '+o+' observation';
 rows.push({events,text:q,index:idx,property:prop,label:answer,available:[0,1,2,3,4,5]});}
 return rows}
console.log(JSON.stringify({train:make(151501,960,false),pilot:make(151502,160,true),confirm:make(151503,160,true),held:make(151504,320,true)}));
