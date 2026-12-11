// Separately authored dynamic-switch evaluation. Six new structural families,
// with both polarities and distinct subjects from all training fixtures.
import {shuffle} from './active-curiosity-fixtures.mjs';
export function makeDynamicEvaluation(){
 const subjects=['Quartz','Topaz','Jasper','Onyx','Opal','Agate','Garnet','Beryl','Ruby','Sapphire','Zircon','Amber'];
 const families=['stale-and-audited','partial-audit','two-stage-correction','mirror-then-conflict','stable-noisy-audits','persistent-ambiguity'];
 const objects=['Process','Rule','Concept','Methodology','Strategy','Argument'];
 const rows=[];
 for(let f=0;f<families.length;f++)for(let i=0;i<subjects.length;i++){
  const positive=i%2===0,g=positive?'supports':'contradicts',b=positive?'contradicts':'supports';
  const claim={id:'dyn_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x, mem=(id,o,stance,source=o)=>({id,origin:syn(o),source:syn(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const evt=(id,fields)=>({id,reviewer:'synthetic:dynamic_eval_reviewer',...fields});
  let initial=[],initialEvents=[],options=[],target=positive?'provisionally-supported':'provisionally-rejected',truth=positive;
  const add=(id,kind,attrs,observations=[],events=[])=>options.push({descriptor:{id,kind,topic:'target',...attrs},payload:{observations,events}});
  const report=(id,o,stance=g)=>add(id,'report',{origin:syn(o)},[mem('mem_'+id,o,stance)]);
  const audit=(id,o,flags)=>add(id,'audit',{origin:syn(o)},[],flags.map((correct,j)=>evt('evt_'+id+'_'+j,{kind:'audit',origin:syn(o),caseId:'case_'+id+'_'+j,correct})));
  const expiry=(id,m,until)=>add(id,'validity',{memoryId:m},[],[evt('evt_'+id,{kind:'expiry',memoryId:m,validUntil:until})]);
  const revise=(id,old,o,stance)=>{const replacement=mem('mem_'+id,o,stance);add(id,'revision',{memoryId:old,origin:syn(o)},[replacement],[evt('evt_'+id,{kind:'supersession',oldId:old,newId:replacement.id})])};
  if(f===0){
   initial=[mem('mem_a','a',b),mem('mem_b','b',b),mem('mem_c','c',g)];
   expiry('lead_a','mem_a',1);audit('lead_b','b',[false,false,false]);report('lead_c','d');audit('lead_d','c',[true,true,true]);report('lead_e','e','may support');
  }else if(f===1){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g)];
   initialEvents=[evt('evt_initial',{kind:'audit',origin:syn('a'),caseId:'case_initial',correct:false})];
   audit('lead_a','a',[false,false]);report('lead_b','c');report('lead_c','d','may support');audit('lead_d','b',[true,true,true]);expiry('lead_e','mem_b',100);
  }else if(f===2){
   initial=[mem('mem_a','a',b),mem('mem_b','b',b)];
   revise('lead_a','mem_a','a',g);audit('lead_b','b',[false,false,false]);report('lead_c','c');expiry('lead_d','mem_b',100);report('lead_e','d','may support');
  }else if(f===3){
   initial=[mem('mem_a','a',g),mem('mem_b','a',g,'mirror_a')];
   report('lead_a','b',b);audit('lead_b','b',[false,false,false]);report('lead_c','c');report('lead_d','d');audit('lead_e','a',[true,true,true]);
  }else if(f===4){
   initial=[mem('mem_a','a',g),mem('mem_b','b',g)];
   expiry('lead_a','mem_a',100);audit('lead_b','a',[true,false,true]);report('lead_c','c',b);audit('lead_d','c',[false,false,false]);report('lead_e','d');
  }else{
   initial=[mem('mem_a','a',g),mem('mem_b','b',b)];
   expiry('lead_a','mem_a',100);audit('lead_b','b',[true,true,true]);report('lead_c','c',g);report('lead_d','d',b);audit('lead_e','a',[true,true,true]);target='contested';
  }
  add('noise_a','report',{origin:syn('noise_a'),topic:'other'},[{id:'mem_noise_a',source:syn('noise_a'),text:'A distant process supports another outcome.'}]);
  report('noise_b','noise_b','may support');audit('noise_c','noise_c',[true,true,false]);
  options=shuffle(options,82109+f*131+i*19).map((o,j)=>({...o,descriptor:{...o.descriptor,id:'candidate_'+j}}));
  rows.push({id:'dynamic_eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents,options,target,truth});
 }
 return rows;
}
