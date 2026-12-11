// Separately authored verification scenarios. Two ordinary reports may be
// checked; no hidden forged identity is passed to decision features.
import {shuffle} from './active-curiosity-fixtures.mjs';
import {TRUSTED_WITNESSES,perturbProvenance} from './provenance-attestation-evaluation.mjs';
export function makeQuorumEvaluation(){
 const subjects=['Aquila','Borealis','Cygnus','Draco','Equuleus','Fornax','Gemini','Hydra','Indus','Lacerta','Monoceros','Norma'];
 const families=['quorum-essential','quorum-audit-tradeoff','quorum-mirror','quorum-conflict','quorum-redundancy','quorum-independent-alternative'];
 const objects=['Technique','Procedure','Framework','Model','Approach','Proposal'],rows=[];
 for(let f=0;f<6;f++)for(let i=0;i<12;i++){
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const claim={id:'quorum_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x;
  const mem=(id,o,stance,source=o)=>({id,origin:syn(o),source:syn(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const report=(id,o,stance=g,source=o)=>({descriptor:{id,kind:'report',topic:'target',origin:syn(o)},payload:{observations:[mem('mem_'+id,o,stance,source)],events:[]}});
  const audit=(id,o,flags)=>({descriptor:{id,kind:'audit',topic:'target',origin:syn(o)},payload:{observations:[],events:flags.map((correct,j)=>({id:'evt_'+id+'_'+j,kind:'audit',reviewer:'synthetic:quorum_reviewer',origin:syn(o),caseId:'case_'+id+'_'+j,correct}))}});
  let initial=[],options=[],target=truth?'provisionally-supported':'provisionally-rejected',forgedId,forgedOrigin;
  if(f===0){
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','a',g,'mirror_a'),report('lead_b','b'),report('lead_c','c','may support'),audit('lead_d','a',[true,true,true])];
   forgedId='mem_lead_b';forgedOrigin=syn('a');
  }else if(f===1){
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','b'),report('lead_b','c','may support'),audit('lead_c','z',[false,false,false]),report('lead_d','d')];
   forgedId='mem_lead_a';forgedOrigin=syn('z');
  }else if(f===2){
   initial=[mem('mem_initial','a',b),mem('mem_extra','e',g)];options=[report('lead_a','b'),report('lead_b','a',b,'mirror_a'),report('lead_c','c'),audit('lead_d','a',[false,false,false])];
   forgedId='mem_lead_b';forgedOrigin=syn('z');
  }else if(f===3){
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','b',b),report('lead_b','c'),audit('lead_c','b',[false,false,false]),report('lead_d','d')];
   forgedId='mem_lead_a';forgedOrigin=syn('a');
  }else if(f===4){
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','a',g,'mirror_a'),report('lead_b','b','may support'),audit('lead_c','a',[true,true,true]),report('lead_d','c','may support')];
   forgedId='mem_lead_a';forgedOrigin=syn('z');target='insufficient-independent-evidence';
  }else{
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','a',g,'mirror_a'),report('lead_b','b'),report('lead_c','c','may support'),audit('lead_d','b',[true,true,true])];
   forgedId='mem_lead_b';forgedOrigin=syn('a');
  }
  options.push({descriptor:{id:'noise_a',kind:'report',topic:'other',origin:syn('noise')},payload:{observations:[{id:'mem_noise',source:syn('noise'),text:'An unrelated process supports another result.'}],events:[]}},audit('noise_b','noise_b',[true,false,true]));
  for(const id of ['mem_lead_a','mem_lead_b']){
   const m=options.flatMap(o=>o.payload?.observations??[]).find(m=>m.id===id);
   options.push({descriptor:{id:'verify_'+id,kind:'verification',topic:'target',reportId:id},attestation:{reportId:id,witnesses:TRUSTED_WITNESSES.map(w=>({id:w,origin:m.origin}))}});
   options.push({descriptor:{id:'resolve_'+id,kind:'resolution',topic:'target',reportId:id},receipt:{reportId:id,witnesses:[{id:'registry-c',origin:m.origin}]}});
  }
  rows.push({id:'quorum_eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents:[],options:shuffle(options,481109+f*137+i*23),target,truth,forgedId,forgedOrigin});
 }
 return rows;
}

export const CONDITIONS=['clean','forged','disputed-honest','disputed-unavailable','disputed-colluding'];
export function perturbQuorum(original,condition){
 if(!CONDITIONS.includes(condition))throw Error('Invalid condition');
 const e=perturbProvenance(original,condition.startsWith('disputed-')?'forged-disputed':condition);
 for(const o of e.options)if(o.receipt?.reportId===e.forgedId){
  if(condition==='disputed-unavailable')o.receipt.witnesses=[];
  if(condition==='disputed-colluding')o.receipt.witnesses[0].origin=e.forgedOrigin;
 }
 return e;
}
