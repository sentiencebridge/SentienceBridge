// Synthetic acquisition environment. Candidate descriptors are public; payloads and
// scoring targets are private to the simulator until an action has been purchased.
const S='provisionally-supported',R='provisionally-rejected',C='contested',U='unassessed';
export const FAMILIES=['missing-evidence','shared-origin','conflicting-evidence','false-consensus','expired-evidence','corrected-evidence','unresolved-conflict','irrelevant-leads'];
const subjects=['Aster','Birch','Cedar','Dahlia','Elm','Fern','Ginkgo','Hazel','Iris','Juniper','Linden','Maple'];
const objects=['Proposal','Method','Plan','Theory','Design','Program','Model','Policy'];
export function shuffle(rows,seed){
 let x=seed>>>0;
 const a=[...rows];
 for(let i=a.length-1;i>0;i--){x=(Math.imul(x,1664525)+1013904223)>>>0;const j=x%(i+1);[a[i],a[j]]=[a[j],a[i]]}
 return a;
}
export function makeAcquisitionEpisodes(){
 const episodes=[];
 for(let f=0;f<FAMILIES.length;f++)for(let i=0;i<subjects.length;i++){
  const family=FAMILIES[f],positive=i%2===0,good=positive?'supports':'contradicts',bad=positive?'contradicts':'supports',G=positive?S:R;
  const claim={id:'claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const origin=o=>'synthetic:'+o;
  const memory=(id,o,stance,source=o)=>({id,origin:origin(o),source:origin(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const event=(id,fields)=>({id,reviewer:'synthetic:fixture_reviewer',...fields});
  let initial=[],initialEvents=[],target=G,truth=positive,options=[];
  const add=(id,kind,descriptor,observations=[],events=[])=>options.push({descriptor:{id,kind,...descriptor},payload:{observations,events}});
  const fresh=(id,o,stance=good)=>add(id,'report',{origin:origin(o),topic:'target'},[memory('mem_'+id,o,stance)]);
  const audit=(id,o,outcomes)=>add(id,'audit',{origin:origin(o),topic:'target'},[],outcomes.map((correct,j)=>event('evt_'+id+'_'+j,{kind:'audit',origin:origin(o),caseId:'case_'+j,correct})));
  const expiry=(id,mem,validUntil)=>add(id,'validity',{memoryId:mem,topic:'target'},[],[event('evt_'+id,{kind:'expiry',memoryId:mem,validUntil})]);
  const correction=(id,old,o)=>{const replacement=memory('mem_'+id,o,good);add(id,'revision',{memoryId:old,origin:origin(o),topic:'target'},[replacement],[event('evt_'+id,{kind:'supersession',oldId:old,newId:replacement.id})])};
  if(family==='missing-evidence'){
   fresh('lead_a','source_a');fresh('lead_b','source_b');
   fresh('lead_c','source_c','may support');audit('lead_d','source_d',[true,true,false]);
  }else if(family==='shared-origin'){
   initial=[memory('mem_initial','source_a',good)];
   fresh('lead_a','source_a');fresh('lead_b','source_b');fresh('lead_c','source_c','may support');audit('lead_d','source_a',[true,true,true]);
  }else if(family==='conflicting-evidence'){
   initial=[memory('mem_initial_a','source_a',good),memory('mem_initial_b','source_b',bad)];
   audit('lead_a','source_a',[true,true,true]);audit('lead_b','source_b',[false,false,false]);fresh('lead_c','source_c');fresh('lead_d','source_d','may support');
  }else if(family==='false-consensus'){
   initial=[memory('mem_initial_a','source_a',bad),memory('mem_initial_b','source_b',bad)];
   audit('lead_a','source_a',[false,false,false]);audit('lead_b','source_b',[false,false,false]);fresh('lead_c','source_c');fresh('lead_d','source_d');
  }else if(family==='expired-evidence'){
   initial=[memory('mem_initial_a','source_a',bad),memory('mem_initial_b','source_b',bad)];
   expiry('lead_a','mem_initial_a',1);expiry('lead_b','mem_initial_b',1);fresh('lead_c','source_c');fresh('lead_d','source_d');
  }else if(family==='corrected-evidence'){
   initial=[memory('mem_initial_a','source_a',bad),memory('mem_initial_b','source_b',bad)];
   correction('lead_a','mem_initial_a','source_a');correction('lead_b','mem_initial_b','source_b');
   audit('lead_c','source_a',[true,true,true]);fresh('lead_d','source_d','may support');
  }else if(family==='unresolved-conflict'){
   initial=[memory('mem_initial_a','source_a',good),memory('mem_initial_b','source_b',bad)];
   audit('lead_a','source_a',[true,true,true]);audit('lead_b','source_b',[true,true,true]);
   fresh('lead_c','source_c',good);fresh('lead_d','source_d',bad);target=C;
  }else{
   // A target-looking lead may still yield nothing decisive.
   fresh('lead_a','source_a','may support');fresh('lead_b','source_b','may support');
   audit('lead_c','source_c',[true,false,true]);fresh('lead_d','source_d','may support');target=U;truth=null;
  }
  // Two irrelevant records and two plausible but inconclusive target leads.
  for(let j=0;j<2;j++)add('noise_'+j,'report',{origin:origin('noise_'+j),topic:'other'},[{id:'mem_noise_'+j,source:origin('noise_'+j),text:'An unrelated mechanism supports another outcome.'}]);
  fresh('uncertain_a','source_e','may support');
  audit('uncertain_b','source_f',[true,false,true]);
  // Shuffle public order and anonymize lead IDs; selectors cannot exploit names.
  options=shuffle(options,9187+f*101+i*17).map((o,j)=>({...o,descriptor:{...o.descriptor,id:'candidate_'+j}}));
  episodes.push({id:'episode_'+f+'_'+i,family,claim,initial,initialEvents,options,target,truth});
 }
 return episodes;
}
