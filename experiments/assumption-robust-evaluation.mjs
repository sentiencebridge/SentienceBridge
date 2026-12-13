// Distinct fixtures for budgeted assumption resolution, including asymmetric
// sensitivity, already invariant claims, and cases requiring both resolutions.
import {emptyAttestations,addAttestation} from './cognitive-provenance-attestation.mjs';
import {shuffle} from './active-curiosity-fixtures.mjs';
export function makeRobustEvaluation(){
 const subjects=['Amber','Bronze','Cerulean','Denim','Ebony','Fuchsia','Gold','Indigo','Jade','Khaki','Magenta','Olivine'];
 const families=['robust-modal','robust-reversed','robust-independent','robust-joint','robust-audited','robust-shared'];
 const witnesses=['registry-a','registry-b'],rows=[];
 for(let f=0;f<6;f++)for(let i=0;i<12;i++){
  const claim={id:'robust_'+f+'_'+i,subject:subjects[i],object:'Method'};
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const syn=x=>'synthetic:'+x;
  const mem=(id,o,stance=g)=>({id,source:syn(id),origin:syn(o),text:claim.subject+' '+stance+' method.'});
  let initial=[mem('mem_base','a')],reports=[],events=[];
  if(f===0)reports=[mem('mem_first',i%3?'b':'a'),mem('mem_second','c','may support')];
  if(f===1)reports=[mem('mem_first','c','may support'),mem('mem_second',i%3?'b':'a')];
  if(f===2){initial.push(mem('mem_extra','e'));reports=[mem('mem_first','b'),mem('mem_second','c')];}
  if(f===3)reports=[mem('mem_first',i%3?'b':'a'),mem('mem_second',i%5?'c':'a')];
  if(f===4){reports=[mem('mem_first','b'),mem('mem_second','z',b)];events=[0,1,2].map(j=>({id:'audit_'+j,kind:'audit',reviewer:syn('resolution_audit'),origin:syn('z'),caseId:'case_'+j,correct:false}));}
  if(f===5)reports=[mem('mem_first',i%4?'b':'a'),mem('mem_second','a')];
  if(i%2&&f>=3)reports=reports.map((m,j)=>({...m,id:j?'mem_first':'mem_second',source:syn(j?'mem_first':'mem_second')}));
  const truthOrigins=Object.fromEntries(reports.map(m=>[m.id,m.origin]));
  let ledger=emptyAttestations();
  for(const m of reports){
   const alternative=m.origin===syn('a')?syn('z'):syn('a');
   // Some true identities are absent from both receipts, but known from
   // the initial observation or audit. This tests distribution shift.
   const hidden=false;
   const os=hidden?[syn('y'),syn('z')===m.origin?syn('x'):syn('z')]:i%2?[alternative,m.origin]:[m.origin,alternative];
   ledger=addAttestation(ledger,{reportId:m.id,witnesses:witnesses.map((id,k)=>({id,origin:os[k]}))},{trustedWitnesses:witnesses});
  }
  const history=shuffle(reports.map((m,j)=>({...m,origin:syn(j?'z':'a')})),671119+f*101+i*29).map(m=>({observations:[m],events:[]}));
  rows.push({id:claim.id,family:families[f],truth,truthOrigins,input:{claim,initial,initialEvents:events,history,ledger,trustedWitnesses:witnesses}});
 }
 return rows;
}

export const CONDITIONS=['witnessed','partial-omission','eligible-omission'];
// Training/evaluation generator only. Never passed to online policy.
// Keep actual identities explicit in observations/audits independently
// of witnesses so the exact finite-table grading remains meaningful.
export function omitWitnesses(original,condition,seed=0){
 const ep=structuredClone(original);
 const packets=[{observations:ep.input.initial,events:ep.input.initialEvents},...ep.input.history];
 const explicit=new Set(packets.flatMap(p=>[...p.observations.map(m=>m.origin||m.source),...p.events.filter(e=>e.kind==='audit').map(e=>e.origin)]));
 let changed=0;
 if(!CONDITIONS.includes(condition))throw Error('Unknown condition');
 for(const [i,r] of ep.input.ledger.records.entries()){
  const truth=ep.truthOrigins[r.reportId];
  if(condition==='witnessed'||!explicit.has(truth)||condition==='partial-omission'&&(seed+i)%2)continue;
  const candidates=[...new Set([...r.witnesses.map(w=>w.origin),...explicit,'synthetic:decoy_u','synthetic:decoy_v'])].filter(x=>x!==truth);
  r.witnesses=r.witnesses.map((w,j)=>({...w,origin:candidates[(seed+j)%candidates.length]}));
  changed++;
 }
 return {...ep,omitted:changed};
}
