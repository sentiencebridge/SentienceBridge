// Separate synthetic evaluation: linked versus unlinked audits, corroboration and lifecycle.
import {shuffle} from './active-curiosity-fixtures.mjs';
export function makeRelationalEvaluation(){
 const subjects=['Alpine','Brook','Canyon','Dune','Evergreen','Foothill','Grove','Highland','Inlet','Junction','Knoll','Lowland'];
 const families=['linked-audit-before-report','minority-source-audit','mirror-and-expiry','late-unreliable-report','correction-and-source-links','unknown-with-no-links'];
 const objects=['Proposal','Protocol','Framework','Mechanism','Design','Claim'],rows=[];
 for(let f=0;f<families.length;f++)for(let i=0;i<subjects.length;i++){
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const claim={id:'relational_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x,mem=(id,o,stance,source=o)=>({id,origin:syn(o),source:syn(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const evt=(id,fields)=>({id,reviewer:'synthetic:relational_eval_reviewer',...fields});
  let initial=[],initialEvents=[],options=[],target=truth?'provisionally-supported':'provisionally-rejected',hiddenTruth=truth;
  const add=(id,kind,attrs,observations=[],events=[])=>options.push({descriptor:{id,kind,topic:'target',...attrs},payload:{observations,events}});
  const report=(id,o,stance=g,source=o)=>add(id,'report',{origin:syn(o)},[mem('mem_'+id,o,stance,source)]);
  const audit=(id,o,flags)=>add(id,'audit',{origin:syn(o)},[],flags.map((correct,j)=>evt('evt_'+id+'_'+j,{kind:'audit',origin:syn(o),caseId:'case_'+id+'_'+j,correct})));
  const expiry=(id,m,until)=>add(id,'validity',{memoryId:m},[],[evt('evt_'+id,{kind:'expiry',memoryId:m,validUntil:until})]);
  const revise=(id,old,o,stance)=>{const replacement=mem('mem_'+id,o,stance);add(id,'revision',{memoryId:old,origin:syn(o)},[replacement],[evt('evt_'+id,{kind:'supersession',oldId:old,newId:replacement.id})])};
  if(f===0){
   initial=[mem('mem_a','a',g)];report('lead_a','b',b);audit('lead_b','b',[false,false,false]);report('lead_c','c');report('lead_d','d');audit('lead_e','a',[true,true,true]);
  }else if(f===1){
   initial=[mem('mem_a','a',g),mem('mem_b','b',g),mem('mem_c','c',b)];
   audit('lead_a','a',[true,true,true]);audit('lead_b','c',[false,false,false]);report('lead_c','d');audit('lead_d','b',[true,true,true]);report('lead_e','e','may support');
  }else if(f===2){
   initial=[mem('mem_a','a',b),mem('mem_b','a',b,'mirror_a'),mem('mem_c','b',g)];
   expiry('lead_a','mem_a',1);expiry('lead_b','mem_b',1);report('lead_c','c');report('lead_d','b',g,'mirror_b');audit('lead_e','a',[true,true,true]);
  }else if(f===3){
   initial=[mem('mem_a','a',g),mem('mem_b','b',g)];
   report('lead_a','c',b);audit('lead_b','c',[false,false,false]);audit('lead_c','a',[true,true,true]);expiry('lead_d','mem_b',100);report('lead_e','d','may support');
  }else if(f===4){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g)];
   revise('lead_a','mem_a','a',g);report('lead_b','c',b);audit('lead_c','c',[false,false,false]);audit('lead_d','a',[true,true,true]);report('lead_e','d');
  }else{
   initial=[mem('mem_a','a','may support')];
   report('lead_a','b','may support');report('lead_b','c','may support');audit('lead_c','d',[true,true,true]);audit('lead_d','e',[false,false,false]);expiry('lead_e','mem_a',100);target='unassessed';hiddenTruth=null;
  }
  add('noise_a','report',{origin:syn('noise_a'),topic:'other'},[{id:'mem_noise_a',source:syn('noise_a'),text:'An unrelated mechanism supports another outcome.'}]);
  report('noise_b','noise_b','may support');audit('noise_c','noise_c',[true,true,false]);
  options=shuffle(options,181109+f*137+i*23).map((o,j)=>({...o,descriptor:{...o.descriptor,id:'candidate_'+j}}));
  rows.push({id:'relational_eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents,options,target,truth:hiddenTruth});
 }
 return rows;
}
