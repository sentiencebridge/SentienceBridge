// Fixed evidence streams, two separately disputed reports, and staged
// externally supplied identity resolutions. No hidden truth enters builder.
import {emptyAttestations,addAttestation} from './cognitive-provenance-attestation.mjs';
import {shuffle} from './active-curiosity-fixtures.mjs';
export const WITNESSES=['registry-a','registry-b'];
export function makeAssumptionEvaluation(){
 const subjects=['Alder','Aspen','Beech','Chestnut','Cypress','Dogwood','Hazel','Linden','Poplar','Sequoia','Spruce','Willow'];
 const families=['redundant','joint-corroboration','shared-mirror','opposing-reports','audited-origin','mixed-independence'];
 const rows=[];
 for(let f=0;f<6;f++)for(let i=0;i<12;i++){
  const claim={id:'assumption_'+f+'_'+i,subject:subjects[i],object:'Protocol'};
  const truth=i%2===0,g=truth?'supports':'contradicts',b=truth?'contradicts':'supports';
  const syn=x=>'synthetic:'+x;
  const mem=(id,o,stance=g)=>({id,source:syn(id),origin:syn(o),text:claim.subject+' '+stance+' protocol.'});
  let initial=[mem('mem_base','a')],reports=[],events=[];
  if(f===0){initial.push(mem('mem_independent','e'));reports=[mem('mem_first','b'),mem('mem_second','c')];}
  if(f===1){reports=[mem('mem_first','b'),mem('mem_second','c')];}
  if(f===2){reports=[mem('mem_first','a'),mem('mem_second','a')];}
  if(f===3){reports=[mem('mem_first','b',b),mem('mem_second','c')];}
  if(f===4){reports=[mem('mem_first','b'),mem('mem_second','z',b)];events=[0,1,2].map(j=>({id:'audit_'+j,kind:'audit',reviewer:syn('external_audit'),origin:syn('z'),caseId:'case_'+j,correct:false}));}
  if(f===5){reports=[mem('mem_first','b'),mem('mem_second','b')];}
  const truthOrigins=Object.fromEntries(reports.map(m=>[m.id,m.origin]));
  const claims=reports.map((m,j)=>({...m,origin:syn(j===0?'a':'z')}));
  let ledger=emptyAttestations();
  for(const [j,m] of reports.entries()){
   const falseOrigin=m.origin===syn('a')?syn('z'):syn('a');
   const witnessOrigins=i%2===0?[m.origin,falseOrigin]:[falseOrigin,m.origin];
   ledger=addAttestation(ledger,{reportId:m.id,witnesses:WITNESSES.map((id,k)=>({id,origin:witnessOrigins[k]}))},{trustedWitnesses:WITNESSES});
  }
  const history=shuffle(claims,581109+f*137+i*23).map(m=>({observations:[m],events:[]}));
  history.push({observations:[],events:[]},{observations:[],events:[]});
  rows.push({id:claim.id,family:families[f],truth,truthOrigins,input:{claim,initial,initialEvents:events,history,ledger,trustedWitnesses:WITNESSES}});
 }
 return rows;
}
