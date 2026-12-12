import assert from 'node:assert/strict';
import {writeFileSync,mkdirSync} from 'node:fs';import {join} from 'node:path';
import {makeLearningPacket} from './cognitive-language-interface.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {emptyAttestations,addAttestation} from './cognitive-provenance-attestation.mjs';
const models=trainRobust();
const origins=['a','b','c','e','z'].map(x=>'synthetic:'+x);
const stances=['supports','contradicts','may support'];
function generator(seed,n,split){
 let state=seed>>>0;
 const rand=k=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return Math.floor(state/4294967296*k);};
 const result=[],seen=new Set();
 while(result.length<n){
  const config=Array.from({length:14},(_,j)=>rand(j<4?3:5));
  const sig=JSON.stringify(config);if(seen.has(sig))continue;seen.add(sig);
  const i=result.length,subject=['Alder','Birch','Cedar','Elm','Fir','Holly','Larch','Maple'][i%8];
  const claim={id:split+'_'+(i*4)+'_0',subject,object:'Method'};
  const mem=(id,o,v)=>({id,source:'synthetic:'+id,origin:origins[o],text:subject+' '+stances[v]+' method.'});
  const initial=[mem('mem_base',config[4],config[0])];
  if(config[5]%2)initial.push(mem('mem_extra',config[6],config[1]));
  const reports=[mem('mem_first',config[7],config[2]),mem('mem_second',config[8],config[3])];
  const truthOrigins=Object.fromEntries(reports.map(m=>[m.id,m.origin]));
  const witnesses=['registry-a','registry-b'];
  let ledger=emptyAttestations();
  for(const [j,m] of reports.entries()){
    const first=config[9+j],second=(first+1+config[11+j]%4)%5;
    ledger=addAttestation(ledger,{reportId:m.id,witnesses:witnesses.map((id,k)=>({id,origin:origins[k?second:first]}))},{trustedWitnesses:witnesses});
  }
  const history=reports.map((m,j)=>({observations:[{...m,origin:origins[(config[13]+j)%5]}],events:[]}));
  if(config[13]%2)history.reverse();
  const input={claim,initial,initialEvents:[],history,ledger,trustedWitnesses:witnesses};
  const packet=makeLearningPacket(input,models);assert(packet.complete&&packet.unresolvedIds.length===2);
  result.push({id:claim.id,split,stage:0,input,packet,truthOrigins,regime:initial.length===2?'two-base':'one-base',signature:sig});
 }
 return result;
}

const previous=[...generator(230031,192,'train'),...generator(230037,120,'test'),...generator(360061,36,'handoff'),...generator(370061,72,'train32'),...generator(370067,36,'test32')];
const train=generator(390061,72,'train32'),test=generator(390067,36,'test32');
const roots=[...train,...test];
assert(new Set(roots.map(r=>r.signature)).size===roots.length);
assert(!roots.some(r=>previous.some(p=>p.signature===r.signature)));
const rows=[];
for(const c of roots){
 const [a,b]=Object.keys(c.truthOrigins);
 const actual=rawAssessment(resolvedInput(c.input,c.truthOrigins));
 for(const [stage,verified] of [['unresolved',{}],['partial',{[a]:c.truthOrigins[a]}],['resolved',c.truthOrigins]]){
  const input=Object.keys(verified).length?resolvedInput(c.input,verified):c.input;
  const packet=makeLearningPacket(input,models);
  assert(packet.complete&&packet.possibleAssessments.includes(actual));
  assert(packet.assessment===actual||packet.assessment==='provenance-undetermined');
  if(stage==='resolved'){assert.equal(packet.unresolvedIds.length,0);assert.equal(packet.assessment,actual);}
  for(const intent of ['assessment','uncertainty','evidence','research'])rows.push({id:c.id+'_'+stage+'_'+intent,root:c.id,split:c.split,stage,intent,context:packet});
 }
}
const dir=process.argv[2];mkdirSync(dir,{recursive:true});writeFileSync(join(dir,'handoff.json'),JSON.stringify(rows,null,2));console.log(JSON.stringify({protocol:'handoff-packets-v34',roots:roots.length,rows:rows.length,unsupported:0}));
