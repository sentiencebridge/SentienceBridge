// Descriptor-only corruption: payloads, truth and grading remain unchanged.
// Corruption is deterministic and label-blind. Origin identifiers are opaque.
import {shuffle} from './active-curiosity-fixtures.mjs';
export const CONDITIONS=['clean','missing-link','mislinked'];
export function perturbDescriptors(ep,condition,seed=1){
 if(!CONDITIONS.includes(condition))throw Error('Unknown descriptor condition');
 const copy=structuredClone(ep);
 if(condition==='clean')return copy;
 const ds=copy.options.map(o=>o.descriptor);
 const candidates=shuffle(ds.filter(d=>['audit','report'].includes(d.kind)&&d.topic==='target'&&d.origin),seed);
 // Prefer an actual declared report/audit pair, without inspecting its payload.
 const linked=candidates.filter(d=>candidates.some(x=>x.kind!==d.kind&&x.origin===d.origin));
 const target=linked[0]||candidates[0];
 if(!target)return copy;
 if(condition==='missing-link'){
  // A missing lineage is represented as a unique opaque placeholder, not
  // as a real source label. The same payload is revealed after acquisition.
  target.origin='synthetic:unresolved_descriptor_'+target.id;
 }else{
  const wrong=candidates.find(d=>d.origin!==target.origin);
  if(wrong)target.origin=wrong.origin;
 }
 return copy;
}
export function makeRobustEvaluation(){
 const subjects=['Anvil','Bellows','Compass','Drill','Engine','Forge','Gauge','Hammer','Lathe','Mill','Pulley','Wrench'];
 const families=['audit-first-with-partial-history','disputed-current-source','expiry-with-replacement','correction-and-new-origin','stable-with-linked-distractor','modal-and-mirrored'];
 const objects=['Protocol','Hypothesis','Framework','Mechanism','Design','Claim'],rows=[];
 for(let f=0;f<families.length;f++)for(let i=0;i<subjects.length;i++){
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const claim={id:'robust_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x,mem=(id,o,stance,source=o)=>({id,origin:syn(o),source:syn(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const evt=(id,fields)=>({id,reviewer:'synthetic:robust_eval_reviewer',...fields});
  let initial=[],initialEvents=[],options=[],target=truth?'provisionally-supported':'provisionally-rejected';
  const add=(id,kind,attrs,observations=[],events=[])=>options.push({descriptor:{id,kind,topic:'target',...attrs},payload:{observations,events}});
  const report=(id,o,stance=g,source=o)=>add(id,'report',{origin:syn(o)},[mem('mem_'+id,o,stance,source)]);
  const audit=(id,o,flags)=>add(id,'audit',{origin:syn(o)},[],flags.map((correct,j)=>evt('evt_'+id+'_'+j,{kind:'audit',origin:syn(o),caseId:'case_'+id+'_'+j,correct})));
  const expiry=(id,m,until)=>add(id,'validity',{memoryId:m},[],[evt('evt_'+id,{kind:'expiry',memoryId:m,validUntil:until})]);
  const revise=(id,old,o,stance)=>{const replacement=mem('mem_'+id,o,stance);add(id,'revision',{memoryId:old,origin:syn(o)},[replacement],[evt('evt_'+id,{kind:'supersession',oldId:old,newId:replacement.id})])};
  if(f===0){
   initial=[mem('mem_a','a',g)];
   initialEvents=[evt('evt_initial',{kind:'audit',origin:syn('b'),caseId:'case_initial',correct:false})];
   report('lead_a','b',b);audit('lead_b','b',[false,false]);report('lead_c','c');report('lead_d','d');audit('lead_e','a',[true,true,true]);
  }else if(f===1){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g),mem('mem_c','c',g)];
   audit('lead_a','a',[false,false,false]);audit('lead_b','b',[true,true,true]);report('lead_c','a',b,'mirror_a');report('lead_d','d');expiry('lead_e','mem_c',100);
  }else if(f===2){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g)];
   expiry('lead_a','mem_a',1);report('lead_b','c');report('lead_c','d',b);audit('lead_d','d',[false,false,false]);audit('lead_e','b',[true,true,true]);
  }else if(f===3){
   initial=[mem('mem_a','a',b),mem('mem_b','b',b)];
   revise('lead_a','mem_a','a',g);audit('lead_b','b',[false,false,false]);report('lead_c','c');audit('lead_d','c',[true,true,true]);report('lead_e','d','may support');
  }else if(f===4){
   initial=[mem('mem_a','a',g),mem('mem_b','b',g)];
   report('lead_a','c',b);audit('lead_b','c',[false,false,false]);report('lead_c','d','may support');audit('lead_d','d',[true,true,true]);expiry('lead_e','mem_a',100);
  }else{
   initial=[mem('mem_a','a',g),mem('mem_b','a',g,'mirror_a')];
   report('lead_a','b','may support');audit('lead_b','b',[true,false,true]);report('lead_c','a',g,'mirror_b');report('lead_d','c','may support');audit('lead_e','c',[true,true,true]);target='insufficient-independent-evidence';
  }
  add('noise_a','report',{origin:syn('noise_a'),topic:'other'},[{id:'mem_noise_a',source:syn('noise_a'),text:'An unrelated process supports another result.'}]);
  report('noise_b','noise_b','may support');audit('noise_c','noise_c',[true,true,false]);
  options=shuffle(options,211109+f*137+i*23).map((o,j)=>({...o,descriptor:{...o.descriptor,id:'candidate_'+j}}));
  rows.push({id:'robust_eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents,options,target,truth});
 }
 return rows;
}
