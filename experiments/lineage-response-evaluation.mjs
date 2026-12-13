// Separate authored source-lineage evaluation; no label is provided to the selector.
import {shuffle} from './active-curiosity-fixtures.mjs';
export function makeResponseEvaluation(){
 const subjects=['Aster','Begonia','Clover','Dahlia','Foxglove','Geranium','Hyacinth','Iris','Jasmine','Lotus','Magnolia','Narcissus'];
 const families=['two-linked-new-origins','contradiction-with-competing-audits','expiry-and-partial-audit','settled-with-multiple-corroboration','revised-and-audited-source','modal-and-unseen-audits'];
 const objects=['Protocol','Method','Theory','Framework','Mechanism','Assessment'],rows=[];
 for(let f=0;f<families.length;f++)for(let i=0;i<subjects.length;i++){
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const claim={id:'response_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x,mem=(id,o,stance,source=o)=>({id,origin:syn(o),source:syn(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const evt=(id,fields)=>({id,reviewer:'synthetic:response_eval_reviewer',...fields});
  let initial=[],initialEvents=[],options=[],target=truth?'provisionally-supported':'provisionally-rejected';
  const add=(id,kind,attrs,observations=[],events=[])=>options.push({descriptor:{id,kind,topic:'target',...attrs},payload:{observations,events}});
  const report=(id,o,stance=g,source=o)=>add(id,'report',{origin:syn(o)},[mem('mem_'+id,o,stance,source)]);
  const audit=(id,o,flags)=>add(id,'audit',{origin:syn(o)},[],flags.map((correct,j)=>evt('evt_'+id+'_'+j,{kind:'audit',origin:syn(o),caseId:'case_'+id+'_'+j,correct})));
  const expiry=(id,m,until)=>add(id,'validity',{memoryId:m},[],[evt('evt_'+id,{kind:'expiry',memoryId:m,validUntil:until})]);
  const revise=(id,old,o,stance)=>{const replacement=mem('mem_'+id,o,stance);add(id,'revision',{memoryId:old,origin:syn(o)},[replacement],[evt('evt_'+id,{kind:'supersession',oldId:old,newId:replacement.id})])};
  if(f===0){
   initial=[mem('mem_a','a',g)];
   report('lead_a','b',b);audit('lead_b','b',[false,false,false]);report('lead_c','c');audit('lead_d','c',[true,true,true]);report('lead_e','d');
  }else if(f===1){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g)];
   audit('lead_a','a',[false,false,false]);audit('lead_b','b',[true,true,true]);report('lead_c','c');audit('lead_d','c',[true,true,true]);report('lead_e','d');
  }else if(f===2){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g),mem('mem_c','a',b,'mirror_a')];
   expiry('lead_a','mem_a',1);audit('lead_b','a',[false,false,false]);report('lead_c','c');audit('lead_d','c',[true,true,true]);report('lead_e','d');
  }else if(f===3){
   initial=[mem('mem_a','a',g),mem('mem_b','b',g)];
   initialEvents=[evt('evt_initial',{kind:'audit',origin:syn('c'),caseId:'case_initial',correct:false})];
   report('lead_a','c',b);audit('lead_b','c',[false,false]);report('lead_c','d');audit('lead_d','d',[true,true,true]);report('lead_e','e');
  }else if(f===4){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g)];
   revise('lead_a','mem_a','a',g);report('lead_b','a',g,'mirror_a');audit('lead_c','a',[true,true,true]);report('lead_d','d');audit('lead_e','d',[true,true,true]);
  }else{
   initial=[mem('mem_a','a',g)];
   report('lead_a','b','may support');audit('lead_b','b',[true,true,true]);report('lead_c','c','may support');audit('lead_d','c',[true,false,true]);audit('lead_e','d',[false,true,true]);target='insufficient-independent-evidence';
  }
  add('noise_a','report',{origin:syn('noise_a'),topic:'other'},[{id:'mem_noise_a',source:syn('noise_a'),text:'An unrelated process supports another result.'}]);
  report('noise_b','noise_b','may support');audit('noise_c','noise_c',[true,true,false]);
  options=shuffle(options,331109+f*137+i*23).map((o,j)=>({...o,descriptor:{...o.descriptor,id:'candidate_'+j}}));
  rows.push({id:'response_eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents,options,target,truth});
 }
 return rows;
}
