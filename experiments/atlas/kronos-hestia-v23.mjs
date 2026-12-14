import {readFileSync} from 'node:fs';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import assert from 'node:assert/strict';
const root=resolve(process.argv[2],'experiments/hestia');const {createHestia}=await import(pathToFileURL(resolve(root,'runtime.mjs')));const {experienceRecords}=await import(pathToFileURL(resolve(root,'experience-v11.mjs')));
const {verifyProperty}=await import(pathToFileURL(resolve(root,'experience-v12.mjs')));
const {directedProperty}=await import(pathToFileURL(resolve(root,'experience-v14.mjs')));
const {verifyDirectedProperty}=await import(pathToFileURL(resolve(root,'experience-v15.mjs')));
const {reviewSequence}=await import(pathToFileURL(resolve(root,'experience-v18.mjs')));const {compareSeries}=await import(pathToFileURL(resolve(root,'experience-v16.mjs')));const {verifySeries}=await import(pathToFileURL(resolve(root,'experience-v17.mjs')));
const c=JSON.parse(readFileSync(resolve(root,'concepts.json'))),w=JSON.parse(readFileSync(resolve(root,'world.json')));
const colors=['gold','blue','green','violet','white','red'],shapes=['circle','square','triangle'],ord=['first','second','third','fourth','fifth','sixth'];
function make(seed,n,held,style){let state=seed;const pick=n=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return Math.floor(state/4294967296*n)};let rows=[];
 for(let i=0;i<n;i++){const h=createHestia(c,w);const events=[];for(let k=0;k<6;k++){h.act({type:'return'});const art=k%2===i%2;if(art){assert(h.act({type:'move',target:'studio'}).ok);let a=pick(6),b=pick(3);while(((a+b)%3===0)!==held){a=pick(6);b=pick(3)}assert(h.act({type:'create',color:colors[a],shape:shapes[b]}).ok)}else{assert(h.act({type:'move',target:'garden'}).ok);for(let z=0,m=pick(6);z<m;z++)h.act({type:'rest'});assert(h.act({type:'observe'}).ok)}}
 const p=experienceRecords(c,w,h.exportJournal());assert.equal(p.records.length,6);for(const e of p.records){if(e.domain==='studio')events.push([0,colors.indexOf(e.properties.color),shapes.indexOf(e.properties.shape),0]);else events.push([1,0,0,e.properties.daylight/25])}
 const idx=pick(6),e=events[idx],prop=e[0]===0?pick(2):2,answer=prop===0?e[1]:prop===1?6+e[2]:9+e[3],property=['color','shape','daylight'][prop],o=ord[idx];
 const singleton=style===2?`at the ${o} observation tell me the ${property}`:i%2?`tell me the ${property} at the ${o} observation`:`what was the ${property} at the ${o} observation`;
 const indices=[0,1,2,3,4,5].filter(k=>events[k][0]===e[0]);const sq={indices,property};const sr=compareSeries(c,w,h.exportJournal(),sq);assert.equal(sr.status,'available');assert.equal(verifySeries(c,w,h.exportJournal(),sq,sr).status,'consistent');const series=sr.relations.map(v=>['decrease','equal','increase','same','different'].indexOf(v));assert(series.every(v=>v>=0));rows.push({events,text:singleton,reference:idx,target:idx,property:prop,operation:0,label:answer,series:{indices,relations:series,endpoint:['decrease','equal','increase','same','different'].indexOf(reviewSequence(c,w,h.exportJournal(),sq).endpoint)}});
 const pool=[0,1,2,3,4,5].filter(k=>k!==idx&&events[k][0]===e[0]);const other=pool[pick(pool.length)];
 for(const [ref,tar] of [[idx,other],[other,idx]]){
  const x=ord[ref],y=ord[tar];
  const q=style===2?`for ${property} compare the ${y} observation relative to the ${x} observation`:style===1?`compare the ${y} observation relative to the ${x} observation for ${property}`:[`compare the ${y} observation relative to the ${x} observation for ${property}`,`for ${property} compare the ${y} observation relative to the ${x} observation`][0];
  const r=directedProperty(c,w,h.exportJournal(),{reference:ref,target:tar,property});assert.equal(r.status,'available');assert.equal(verifyDirectedProperty(c,w,h.exportJournal(),{reference:ref,target:tar,property},r).status,'consistent');
  rows.push({events,text:q,reference:ref,target:tar,property:prop,operation:1,label:14+['less','equal','greater','same','different'].indexOf(r.relation)});
 }
 }
 return rows}
console.log(JSON.stringify({train:make(231601,640,false,0),pilot:make(231602,120,true,1),confirm:make(231603,120,true,1),held:make(231604,240,true,2)}));
