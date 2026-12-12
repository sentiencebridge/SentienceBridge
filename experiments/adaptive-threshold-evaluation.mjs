// Separate authored synthetic scenarios for progress-sensitive thresholds.
// No labels or unrevealed packets are supplied to the policy.
import {shuffle} from './active-curiosity-fixtures.mjs';
export function makeAdaptiveEvaluation(){
 const subjects=['Arctic','Boreal','Coral','Delta','Estuary','Fjord','Glacier','Heath','Island','Lagoon','Marsh','Tundra'];
 const families=['empty-to-audited','stale-with-modal','correction-after-audit','productive-conflict','duplicate-plateau','stable-check-plateau'];
 const objects=['Protocol','Hypothesis','Framework','Proposal','Mechanism','Technique'],rows=[];
 for(let f=0;f<families.length;f++)for(let i=0;i<subjects.length;i++){
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const claim={id:'adaptive_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x,mem=(id,o,stance,source=o)=>({id,origin:syn(o),source:syn(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const evt=(id,fields)=>({id,reviewer:'synthetic:adaptive_eval_reviewer',...fields});
  let initial=[],initialEvents=[],options=[],target=truth?'provisionally-supported':'provisionally-rejected',hiddenTruth=truth;
  const add=(id,kind,attrs,observations=[],events=[])=>options.push({descriptor:{id,kind,topic:'target',...attrs},payload:{observations,events}});
  const report=(id,o,stance=g,source=o)=>add(id,'report',{origin:syn(o)},[mem('mem_'+id,o,stance,source)]);
  const audit=(id,o,flags)=>add(id,'audit',{origin:syn(o)},[],flags.map((correct,j)=>evt('evt_'+id+'_'+j,{kind:'audit',origin:syn(o),caseId:'case_'+id+'_'+j,correct})));
  const expiry=(id,m,until)=>add(id,'validity',{memoryId:m},[],[evt('evt_'+id,{kind:'expiry',memoryId:m,validUntil:until})]);
  const revise=(id,old,o,stance)=>{const replacement=mem('mem_'+id,o,stance);add(id,'revision',{memoryId:old,origin:syn(o)},[replacement],[evt('evt_'+id,{kind:'supersession',oldId:old,newId:replacement.id})])};
  if(f===0){
   report('lead_a','a',b);audit('lead_b','a',[false,false,false]);report('lead_c','b');report('lead_d','c');report('lead_e','d','may support');
  }else if(f===1){
   initial=[mem('mem_a','a',b),mem('mem_b','b','may support')];
   expiry('lead_a','mem_a',1);expiry('lead_b','mem_b',100);report('lead_c','c');report('lead_d','d');audit('lead_e','a',[true,true,true]);
  }else if(f===2){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g)];
   initialEvents=[evt('evt_initial',{kind:'audit',origin:syn('a'),caseId:'case_initial',correct:true})];
   revise('lead_a','mem_a','a',g);audit('lead_b','a',[true,true]);report('lead_c','c');report('lead_d','d','may support');expiry('lead_e','mem_b',100);
  }else if(f===3){
   initial=[mem('mem_a','a',b),mem('mem_b','b',g),mem('mem_c','c',g)];
   audit('lead_a','a',[false,false,false]);audit('lead_b','b',[true,true,true]);report('lead_c','d',g);report('lead_d','e','may support');expiry('lead_e','mem_c',100);
  }else if(f===4){
   initial=[mem('mem_a','a',g)];
   report('lead_a','a',g,'mirror_one');report('lead_b','a',g,'mirror_two');report('lead_c','b','may support');audit('lead_d','a',[true,true,true]);expiry('lead_e','mem_a',100);
   target='insufficient-independent-evidence';
  }else{
   initial=[mem('mem_a','a',g),mem('mem_b','b',g)];
   expiry('lead_a','mem_a',100);audit('lead_b','a',[true,true,true]);report('lead_c','a',g,'mirror_a');report('lead_d','c',b);audit('lead_e','c',[false,false,false]);
  }
  add('noise_a','report',{origin:syn('noise_a'),topic:'other'},[{id:'mem_noise_a',source:syn('noise_a'),text:'A distant process supports another outcome.'}]);
  report('noise_b','noise_b','may support');audit('noise_c','noise_c',[true,true,false]);
  options=shuffle(options,121109+f*137+i*23).map((o,j)=>({...o,descriptor:{...o.descriptor,id:'candidate_'+j}}));
  rows.push({id:'adaptive_eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents,options,target,truth:hiddenTruth});
 }
 return rows;
}
