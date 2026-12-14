import {readFileSync} from 'node:fs';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import assert from 'node:assert/strict';
const root=resolve(process.argv[2],'experiments/hestia');
const {createHestia}=await import(pathToFileURL(resolve(root,'runtime.mjs')));
const {recallTrialSequence,comparePlantHistory}=await import(pathToFileURL(resolve(root,'experience-v4.mjs')));
const {experientialQuestion}=await import(pathToFileURL(resolve(root,'experience-v5.mjs')));
const {languageEpisode}=await import(pathToFileURL(resolve(root,'experience-v6.mjs')));
const {boundedLanguageEpisode}=await import(pathToFileURL(resolve(root,'experience-v7.mjs')));
const {detachedEpisode}=await import(pathToFileURL(resolve(root,'experience-v8.mjs')));
const c=JSON.parse(readFileSync(resolve(root,'concepts.json'))),w=JSON.parse(readFileSync(resolve(root,'world.json')));
function make(seed,n,parity,held){let state=seed;const rand=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296};const pick=n=>Math.floor(rand()*n);const rows=[];
 for(let i=0;i<n;i++){
  const h=createHestia(c,w);assert(h.act({type:'move',target:'lab'}).ok);
  const earlier=pick(4),later=earlier+1+pick(5-earlier),plant=pick(2),label=i%3;
  const values=Array.from({length:6},()=>[10+2*pick(40)+parity,10+2*pick(40)+parity]);
  const x=10+2*pick(35)+parity,delta=2*(1+pick(4));values[earlier][plant]=x;values[later][plant]=label===0?x-delta:label===1?x:x+delta;
  for(const [lightA,lightB] of values)assert(h.act({type:'experiment',lightA,lightB}).ok);
  const journal=h.exportJournal();const r=recallTrialSequence(c,w,journal,later+2,8);assert.equal(r.events.length,later+1);
  const cmp=comparePlantHistory(c,w,journal,{plant,earlier:earlier+2,later:later+2,asOf:later+2});
  assert.equal(cmp.relation,['decrease','equal','increase'][label]);assert.equal(cmp.authority,false);assert.equal(cmp.ingestion,false);assert.equal(cmp.evidence.length,2);
  const packet=experientialQuestion(c,w,journal,{plant,earlier:earlier+2,later:later+2,asOf:7});assert.equal(packet.events.length,6);assert.equal(packet.authority,false);
  const features=packet.events.map(e=>[e.growth[0]/8,e.growth[1]/8,e.sequence-2]);
  const ord=['first','second','third','fourth','fifth','sixth'],name=plant?'b':'a',e=ord[earlier],l=ord[later];
  const templates=held?[`between the ${e} and ${l} trials how did plant ${name} change`,`for plant ${name} compare the ${e} trial with the ${l} trial`]:[`how did plant ${name} change from the ${e} trial to the ${l} trial`,`compare plant ${name} between the ${e} and ${l} trials`,`from the ${e} trial to the ${l} trial what change for plant ${name}`,`what change for plant ${name} from the ${e} to the ${l} trial`];
  const text=templates[pick(templates.length)];const raw=detachedEpisode(c,w,journal,{text,asOf:7});assert(Object.isFrozen(raw.events));assert.equal(raw.scopeAssessment,'unassessed');assert.equal(raw.availableSequences.length,6);
  assert.deepEqual(raw.events,packet.events);assert.equal(raw.questionText,text);
  rows.push({features,text,question:[earlier,later,plant],label,length:6});
 }return rows}
console.log(JSON.stringify({train:make(1212101,1536,0,false),pilot:make(1212102,192,1,false),confirm:make(1212103,192,1,false),held:make(1212104,384,1,false),paraphrase:make(1212105,384,1,true)}));
