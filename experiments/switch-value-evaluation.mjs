// New evaluation templates, distinct subjects and structural combinations.
// Authored truth and final target never enter the strategy selector.
import {shuffle} from './active-curiosity-fixtures.mjs';
export function makeSwitchEvaluation(){
 const subjects=['Acacia','Beetle','Crane','Dolphin','Egret','Falcon','Gecko','Heron','Ibex','Jackal','Koala','Lynx'];
 const families=['mixed-expiry-correction','two-part-audit','correction-with-mirror','stable-with-false-lead','late-conflict','persistent-gap'];
 const objects=['Schema','Pattern','Design','Model','Rule','Thesis'],rows=[];
 for(let f=0;f<families.length;f++)for(let i=0;i<subjects.length;i++){
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const claim={id:'switch_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x,mem=(id,o,stance,source=o)=>({id,origin:syn(o),source:syn(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const evt=(id,fields)=>({id,reviewer:'synthetic:switch_eval_reviewer',...fields});
  let initial=[],initialEvents=[],options=[],target=truth?'provisionally-supported':'provisionally-rejected',hiddenTruth=truth;
  const add=(id,kind,attrs,observations=[],events=[])=>options.push({descriptor:{id,kind,topic:'target',...attrs},payload:{observations,events}});
  const report=(id,o,stance=g)=>add(id,'report',{origin:syn(o)},[mem('mem_'+id,o,stance)]);
  const audit=(id,o,flags)=>add(id,'audit',{origin:syn(o)},[],flags.map((correct,j)=>evt('evt_'+id+'_'+j,{kind:'audit',origin:syn(o),caseId:'case_'+id+'_'+j,correct})));
  const expiry=(id,m,until)=>add(id,'validity',{memoryId:m},[],[evt('evt_'+id,{kind:'expiry',memoryId:m,validUntil:until})]);
  const revise=(id,old,o,stance)=>{const replacement=mem('mem_'+id,o,stance);add(id,'revision',{memoryId:old,origin:syn(o)},[replacement],[evt('evt_'+id,{kind:'supersession',oldId:old,newId:replacement.id})])};
  if(f===0){
   initial=[mem('mem_a','a',b),mem('mem_b','b',b)];
   expiry('lead_a','mem_a',1);revise('lead_b','mem_b','b',g);report('lead_c','c');report('lead_d','d');audit('lead_e','b',[true,true,true]);
  }else if(f===1){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g)];
   audit('lead_a','a',[false,false]);audit('lead_b','a',[false,false]);report('lead_c','c');report('lead_d','d','may support');audit('lead_e','b',[true,true,true]);
  }else if(f===2){
   initial=[mem('mem_a','a',b),mem('mem_b','a',b,'mirror_a'),mem('mem_c','c',g)];
   revise('lead_a','mem_a','a',g);expiry('lead_b','mem_b',1);report('lead_c','d');audit('lead_d','a',[true,true,true]);report('lead_e','e','may support');
  }else if(f===3){
   initial=[mem('mem_a','a',g),mem('mem_b','b',g)];
   expiry('lead_a','mem_a',100);report('lead_b','c',b);audit('lead_c','c',[false,false,false]);report('lead_d','d',g);audit('lead_e','a',[true,true,true]);
  }else if(f===4){
   initial=[mem('mem_a','a',g)];
   report('lead_a','b',g);report('lead_b','c',b);audit('lead_c','c',[true,true,true]);report('lead_d','d',g);audit('lead_e','a',[true,true,true]);target='contested';
  }else{
   initial=[mem('mem_a','a','may support'),mem('mem_b','b','may support')];
   expiry('lead_a','mem_a',100);audit('lead_b','b',[true,false,true]);report('lead_c','c','may support');report('lead_d','d','may support');report('lead_e','e','may support');target='unassessed';hiddenTruth=null;
  }
  add('noise_a','report',{origin:syn('noise_a'),topic:'other'},[{id:'mem_noise_a',source:syn('noise_a'),text:'A distant process supports another outcome.'}]);
  report('noise_b','noise_b','may support');audit('noise_c','noise_c',[true,true,false]);
  options=shuffle(options,99109+f*137+i*23).map((o,j)=>({...o,descriptor:{...o.descriptor,id:'candidate_'+j}}));
  rows.push({id:'switch_eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents,options,target,truth:hiddenTruth});
 }
 return rows;
}
