// New synthetic evidence worlds. Only evaluator sees pristine identities.
import {shuffle} from './active-curiosity-fixtures.mjs';
export const CONDITIONS=['clean','forged','forged-disputed'];
export const TRUSTED_WITNESSES=['registry-a','registry-b'];
export function makeAttestationEvaluation(){
 const subjects=['Atlas','Basin','Cairn','Dome','Escarpment','Flint','Granite','Harbor','Isthmus','Jetty','Karst','Mesa'];
 const families=['forged-independence','forged-shared-origin','misattributed-audited-source','hidden-contradictory-source','forged-corroboration','disputed-modal-source'];
 const objects=['Protocol','Method','Theory','Framework','Mechanism','Assessment'],rows=[];
 for(let f=0;f<6;f++)for(let i=0;i<12;i++){
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const claim={id:'attestation_claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  const syn=x=>'synthetic:'+x;
  const mem=(id,o,stance,source=o)=>({id,origin:syn(o),source:syn(source),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.'});
  const audit=(id,o,flags)=>({descriptor:{id,kind:'audit',topic:'target',origin:syn(o)},payload:{observations:[],events:flags.map((correct,j)=>({id:'evt_'+id+'_'+j,kind:'audit',reviewer:'synthetic:attestation_reviewer',origin:syn(o),caseId:'case_'+id+'_'+j,correct}))}});
  const report=(id,o,stance=g,source=o)=>({descriptor:{id,kind:'report',topic:'target',origin:syn(o)},payload:{observations:[mem('mem_'+id,o,stance,source)],events:[]}});
  let initial=[],initialEvents=[],options=[],target=truth?'provisionally-supported':'provisionally-rejected',forgedId,forgedOrigin;
  if(f===0){
   initial=[mem('mem_initial','a',b)];options=[report('lead_a','a',b,'mirror_a'),report('lead_b','b'),report('lead_c','c'),audit('lead_d','a',[false,false,false])];
   forgedId='mem_lead_a';forgedOrigin=syn('z');
  }else if(f===1){
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','b'),report('lead_b','a',g,'mirror_a'),audit('lead_c','a',[true,true,true]),report('lead_d','c','may support')];
   forgedId='mem_lead_a';forgedOrigin=syn('a');
  }else if(f===2){
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','b'),audit('lead_b','z',[false,false,false]),report('lead_c','c','may support'),audit('lead_d','a',[true,true,true])];
   forgedId='mem_lead_a';forgedOrigin=syn('z');
  }else if(f===3){
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','b',b),audit('lead_b','b',[false,false,false]),report('lead_c','c'),audit('lead_d','a',[true,true,true])];
   forgedId='mem_lead_a';forgedOrigin=syn('a');
  }else if(f===4){
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','a',g,'mirror_a'),report('lead_b','b','may support'),audit('lead_c','a',[true,true,true]),report('lead_d','c','may support')];
   forgedId='mem_lead_a';forgedOrigin=syn('z');target='insufficient-independent-evidence';
  }else{
   initial=[mem('mem_initial','a',g)];options=[report('lead_a','b'),audit('lead_b','b',[true,true,true]),report('lead_c','a',g,'mirror_a'),report('lead_d','c','may support')];
   forgedId='mem_lead_a';forgedOrigin=syn('a');
  }
  options.push({descriptor:{id:'noise_a',kind:'report',topic:'other',origin:syn('noise')},payload:{observations:[{id:'mem_noise',source:syn('noise'),text:'An unrelated process supports another result.'}],events:[]}},audit('noise_b','noise_b',[true,true,false]));
  for(const m of [initial[0],options[0].payload.observations[0]]){
   options.push({descriptor:{id:'verify_'+m.id,kind:'verification',topic:'target',reportId:m.id},attestation:{reportId:m.id,witnesses:TRUSTED_WITNESSES.map(id=>({id,origin:m.origin}))}});
  }
  rows.push({id:'attestation_eval_'+f+'_'+i,family:families[f],claim,initial,initialEvents,options:shuffle(options,361109+f*137+i*23),target,truth,forgedId,forgedOrigin});
 }
 return rows;
}
export function perturbProvenance(original,condition){
 if(!CONDITIONS.includes(condition))throw Error('Unknown condition');
 const e=structuredClone(original);
 if(condition==='clean')return e;
 for(const o of e.options){
  if(o.payload?.observations.some(m=>m.id===e.forgedId)){
   for(const m of o.payload.observations)if(m.id===e.forgedId)m.origin=e.forgedOrigin;
   o.descriptor.origin=e.forgedOrigin;
  }
  if(condition==='forged-disputed'&&o.attestation?.reportId===e.forgedId)o.attestation.witnesses[1].origin=e.forgedOrigin;
 }
 return e;
}
