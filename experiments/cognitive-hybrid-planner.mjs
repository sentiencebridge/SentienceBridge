// Hybrid acquisition: explicit validity/correction and disconfirmation priorities,
// with bounded hypothetical lookahead to choose among similarly useful actions.
import {planResearch,planningState} from './cognitive-research-planner.mjs';
const decisive=x=>['provisionally-supported','provisionally-rejected'].includes(x);
export function hybridPlan(descriptors,state,report,remaining,{horizon=2,priorities=true}={}){
 const s=planningState(state,report),claim=report.claim,active=new Set(claim.activeMemoryIds);
 const currentOrigins=new Set(s.votes.map(v=>v.origin));
 const unresolvedAudit=d=>d.kind==='audit'&&currentOrigins.has(d.origin)&&!(s.audits[d.origin]?.samples>=3);
 const life=d=>['revision','validity'].includes(d.kind)&&active.has(d.memoryId);
 const relevant=descriptors.filter(d=>d.topic==='target');
 const audit=relevant.filter(unresolvedAudit);
 const lifecycle=relevant.filter(life);
 const discoveredUnreliable=claim.excluded.some(x=>x.reasons.includes('low-historical-reliability'));
 let pool=descriptors,reason='unconstrained-lookahead';
 if(priorities){
  if(lifecycle.length){pool=lifecycle;reason='check-current-evidence-lifecycle'}
  else if(audit.length&&(decisive(claim.assessment)||claim.assessment==='contested'||discoveredUnreliable)){
   pool=audit;reason='challenge-current-source-reliability';
  }else{
   const novel=relevant.filter(d=>d.kind==='report'&&!currentOrigins.has(d.origin)&&!s.audits[d.origin]?.excluded);
   if(novel.length){pool=novel;reason='seek-independent-evidence'}
   else if(audit.length){pool=audit;reason='audit-remaining-evidence'}
   else if(relevant.length){pool=relevant;reason='remaining-relevant-leads'}
  }
 }
 const result=planResearch(descriptors,state,report,remaining,{horizon,firstIds:pool.map(d=>d.id)});
 return {...result,reason,eligibleFirstActions:pool.map(d=>d.id)};
}
