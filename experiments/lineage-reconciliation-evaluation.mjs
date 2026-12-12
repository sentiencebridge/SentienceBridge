// Separate authored source-lineage evaluation; no label is provided to the selector.
import {shuffle} from './active-curiosity-fixtures.mjs';
export function makeReconciliationEvaluation(){
 const subjects=['Anchor','Barge','Canoe','Dinghy','Ferry','Galleon','Kayak','Launch','Raft','Schooner','Trawler','Yacht'];
 const families=['crosslinked-contradiction','linked-current-mirror','expired-duplicate-and-new-audit','partial-audit-and-competing-link','revised-origin-conflict','modal-crosslinks'];
 const objects=['Protocol','Method','Theory','Framework','Mechanism','Assessment'],rows=[];
 for(let f=0;f<families.length;f++)for(let i=0;i<subjects.length;i++){
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const claim={id:'reconciliation_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x,mem=(id,o,stance,source=o)=>({id,origin:syn(o),source:syn(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const evt=(id,fields)=>({id,reviewer:'synthetic:reconciliation_eval_reviewer',...fields});
  let initial=[],initialEvents=[],options=[],target=truth?'provisionally-supported':'provisionally-rejected';
  const add=(id,kind,attrs,observations=[],events=[])=>options.push({descriptor:{id,kind,topic:'target',...attrs},payload:{observations,events}});
  const report=(id,o,stance=g,source=o)=>add(id,'report',{origin:syn(o)},[mem('mem_'+id,o,stance,source)]);
  const audit=(id,o,flags)=>add(id,'audit',{origin:syn(o)},[],flags.map((correct,j)=>evt('evt_'+id+'_'+j,{kind:'audit',origin:syn(o),caseId:'case_'+id+'_'+j,correct})));
  const expiry=(id,m,until)=>add(id,'validity',{memoryId:m},[],[evt('evt_'+id,{kind:'expiry',memoryId:m,validUntil:until})]);
  const revise=(id,old,o,stance)=>{const replacement=mem('mem_'+id,o,stance);add(id,'revision',{memoryId:old,origin:syn(o)},[replacement],[evt('evt_'+id,{kind:'supersession',oldId:old,newId:replacement.id})])};
  if(f===0){
   initial=[mem('mem_a','a',g)];
   report('lead_a','b',b);audit('lead_b','b',[false,false,false]);report('lead_c','c');audit('lead_d','a',[true,true,true]);report('lead_e','d');
  }else if(f===1){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g)];
   audit('lead_a','a',[false,false,false]);report('lead_b','a',b,'mirror_a');report('lead_c','c');audit('lead_d','c',[true,true,true]);expiry('lead_e','mem_b',100);
  }else if(f===2){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g),mem('mem_c','a',b,'mirror_a')];
   expiry('lead_a','mem_a',1);expiry('lead_b','mem_c',1);report('lead_c','c');audit('lead_d','c',[true,true,true]);report('lead_e','a',b,'mirror_b');
   target='contested';
  }else if(f===3){
   initial=[mem('mem_a','a',g),mem('mem_b','b',g)];
   initialEvents=[evt('evt_initial',{kind:'audit',origin:syn('c'),caseId:'case_initial',correct:false})];
   report('lead_a','c',b);audit('lead_b','c',[false,false]);report('lead_c','d');audit('lead_d','d',[true,true,true]);report('lead_e','b',g,'mirror_b');
  }else if(f===4){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g)];
   revise('lead_a','mem_a','a',g);report('lead_b','c',b);audit('lead_c','c',[false,false,false]);report('lead_d','d');audit('lead_e','d',[true,true,true]);
  }else{
   initial=[mem('mem_a','a',g)];
   report('lead_a','b','may support');audit('lead_b','b',[true,true,true]);report('lead_c','a',g,'mirror_a');report('lead_d','c','may support');audit('lead_e','a',[false,true,true]);target='insufficient-independent-evidence';
  }
  add('noise_a','report',{origin:syn('noise_a'),topic:'other'},[{id:'mem_noise_a',source:syn('noise_a'),text:'An unrelated process supports another result.'}]);
  report('noise_b','noise_b','may support');audit('noise_c','noise_c',[true,true,false]);
  options=shuffle(options,301109+f*137+i*23).map((o,j)=>({...o,descriptor:{...o.descriptor,id:'candidate_'+j}}));
  rows.push({id:'reconciliation_eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents,options,target,truth});
 }
 return rows;
}
