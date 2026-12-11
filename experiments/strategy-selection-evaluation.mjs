// Separate evaluation structures. No training episode, subject, or payload reused.
// Labels authored from simulated credible current evidence, not model output.
import {shuffle} from './active-curiosity-fixtures.mjs';
export function makeStrategyEvaluation(){
 const subjects=['Alder','Bamboo','Cypress','Dogwood','Elder','Fir','Hawthorn','Ivy','Lilac','Magnolia','Oak','Pine'];
 const objects=['Protocol','Hypothesis','Framework','Procedure','Mechanism','Approach','System','Technique'];
 const families=['mirrored-gap','audit-plus-fresh','mixed-lifecycle','three-way-conflict','stable-with-checks','audited-distractor','unresolved-three-way','modal-only'];
 const result=[];
 for(let f=0;f<families.length;f++)for(let i=0;i<subjects.length;i++){
  const positive=i%2===0,g=positive?'supports':'contradicts',b=positive?'contradicts':'supports';
  const G=positive?'provisionally-supported':'provisionally-rejected';
  const claim={id:'eval_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x;
  const mem=(id,o,stance,source=o)=>({id,source:syn(source),origin:syn(o),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const evt=(id,fields)=>({id,reviewer:'synthetic:eval_reviewer',...fields});
  let initial=[],initialEvents=[],options=[],target=G,truth=positive;
  const add=(id,kind,attrs,observations=[],events=[])=>options.push({descriptor:{id,kind,topic:'target',...attrs},payload:{observations,events}});
  const report=(id,o,stance=g)=>add(id,'report',{origin:syn(o)},[mem('mem_'+id,o,stance)]);
  const audit=(id,o,flags)=>add(id,'audit',{origin:syn(o)},[],flags.map((correct,j)=>evt('evt_'+id+'_'+j,{kind:'audit',origin:syn(o),caseId:'case_'+id+'_'+j,correct})));
  const expiry=(id,m,until)=>add(id,'validity',{memoryId:m},[],[evt('evt_'+id,{kind:'expiry',memoryId:m,validUntil:until})]);
  const revise=(id,old,o,stance)=>{const replacement=mem('mem_'+id,o,stance);add(id,'revision',{memoryId:old,origin:syn(o)},[replacement],[evt('evt_'+id,{kind:'supersession',oldId:old,newId:replacement.id})])};
  if(f===0){
   initial=[mem('mem_a','a',g),mem('mem_b','a',g,'mirror_a')];
   report('lead_a','b');report('lead_b','c');report('lead_c','a');report('lead_d','d','may support');
   audit('lead_e','a',[true,true,true]);
  }else if(f===1){
   initial=[mem('mem_a','a',b)];
   audit('lead_a','a',[false,false,false]);report('lead_b','b');report('lead_c','c');
   report('lead_d','d','may support');audit('lead_e','e',[true,false,true]);
  }else if(f===2){
   initial=[mem('mem_a','a',b),mem('mem_b','b',b),mem('mem_c','c',g)];
   expiry('lead_a','mem_a',1);revise('lead_b','mem_b','b',g);expiry('lead_c','mem_c',100);
   report('lead_d','d');audit('lead_e','a',[true,true,true]);
  }else if(f===3){
   initial=[mem('mem_a','a',g),mem('mem_b','b',b),mem('mem_c','c',b)];
   audit('lead_a','b',[false,false,false]);audit('lead_b','c',[false,false,false]);
   report('lead_c','d');audit('lead_d','a',[true,true,true]);report('lead_e','e','may support');
  }else if(f===4){
   initial=[mem('mem_a','a',g),mem('mem_b','b',g)];
   expiry('lead_a','mem_a',100);audit('lead_b','a',[true,true,true]);audit('lead_c','b',[true,true,true]);
   report('lead_d','c',g);report('lead_e','d','may support');
  }else if(f===5){
   initial=[mem('mem_a','a',g)];
   // A contrary source can be excluded using historical audit records.
   report('lead_a','b',b);audit('lead_b','b',[false,false,false]);report('lead_c','c',g);
   report('lead_d','d',g);expiry('lead_e','mem_a',100);
  }else if(f===6){
   initial=[mem('mem_a','a',g),mem('mem_b','b',g),mem('mem_c','c',b)];
   audit('lead_a','a',[true,true,true]);audit('lead_b','c',[true,true,true]);
   report('lead_c','d',b);expiry('lead_d','mem_b',100);report('lead_e','e',g);target='contested';
  }else{
   initial=[mem('mem_a','a','may support')];
   report('lead_a','b','may support');report('lead_b','c','may support');report('lead_c','d','may support');
   audit('lead_d','a',[true,false,true]);expiry('lead_e','mem_a',100);target='unassessed';truth=null;
  }
  // One nonmatching document, one modal report, and one audit of an unrelated origin.
  add('noise_a','report',{origin:syn('noise_a'),topic:'other'},[{id:'mem_noise_a',source:syn('noise_a'),text:'A distant process supports another outcome.'}]);
  report('noise_b','noise_b','may support');audit('noise_c','noise_c',[true,true,false]);
  options=shuffle(options,77101+f*131+i*19).map((o,j)=>({...o,descriptor:{...o.descriptor,id:'candidate_'+j}}));
  result.push({id:'eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents,options,target,truth});
 }
 return result;
}
