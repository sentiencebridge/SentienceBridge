import {buildCanonical,canonicalAssignment,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {rawAssessment,resolvedInput,buildEnvironments,summarizeEnvironments} from './cognitive-assumption-environments.mjs';
import {addAttestation} from './cognitive-provenance-attestation.mjs';
import {makeRobustEvaluation} from './assumption-robust-evaluation.mjs';
export function makeCanonicalCases(){
 return makeRobustEvaluation().map((ep,i)=>{
  const x=structuredClone(ep),subject='Canonical '+String.fromCharCode(65+Math.floor(i/26),65+i%26);
  const old=x.input.claim.subject;
  x.input.claim.subject=subject;x.input.claim.id='canonical_'+i;x.id=x.input.claim.id;
  for(const m of [...x.input.initial,...x.input.history.flatMap(p=>p.observations)])m.text=m.text.replace(old,subject);
  const origin='synthetic:a',third={id:'mem_third',source:'synthetic:mem_third',origin,text:subject+' '+(i%3===0?'contradicts':i%3===1?'supports':'may support')+' method.'};
  x.input.history.push({observations:[third],events:[]});
  x.input.ledger=addAttestation(x.input.ledger,{reportId:third.id,witnesses:[{id:'registry-a',origin:'synthetic:a'},{id:'registry-b',origin:'synthetic:z'}]},{trustedWitnesses:x.input.trustedWitnesses});
  return x;
 });
}
export function evaluateCanonical(episodes=makeCanonicalCases(),{bruteEvery=12}={}){
 let canonicalWorlds=0,cartesianWorlds=0,bruteChecks=0,fullChecks=0,partialChecks=0,labelChecks=0;
 const rows=[];
 for(const [i,ep] of episodes.entries()){
  const prior=JSON.stringify(ep.input),table=buildCanonical(ep.input,{limit:1024});
  if(!table.complete)throw Error(ep.id+': '+table.reason);
  const summary=summarizeCanonical(table),[a,b,c]=table.ids;
  const novel=['synthetic:unseen_x','synthetic:unseen_y','synthetic:unseen_z'];
  const assignments=[
   {[a]:novel[0],[b]:novel[0],[c]:novel[0]},
   {[a]:novel[0],[b]:novel[1],[c]:novel[2]},
   {[a]:novel[0],[b]:novel[1],[c]:novel[0]},
   {[a]:ep.truthOrigins[a]??'synthetic:a',[b]:novel[0],[c]:'synthetic:z'}
  ];
  const lookup=new Map(table.worlds.map(w=>[JSON.stringify(w.assumptions),w.assessment]));
  function check(actual){
   const mapped=canonicalAssignment(table,actual),truth=rawAssessment(resolvedInput(ep.input,actual));
   if(lookup.get(JSON.stringify(mapped))!==truth||!summary.possible.includes(truth))throw Error('Wrong canonical assessment '+ep.id);
   const labels=summary.labels.filter(l=>Object.entries(l.assumptions).every(([k,v])=>mapped[k]===v));
   if(!labels.length||labels.some(l=>l.assessment!==truth))throw Error('Unsound label '+ep.id);
   labelChecks++;return truth;
  }
  for(const actual of assignments){
   const truth=check(actual);fullChecks++;
   for(const id of table.ids){
    const revised=resolvedInput(ep.input,{[id]:actual[id]});
    const t=buildCanonical(revised,{limit:1024}),old=buildEnvironments(revised,{limit:256});
    if(!t.complete||!old.complete)throw Error('Partial revision incomplete');
    const a=summarizeCanonical(t),b=summarizeEnvironments(old);
    if(JSON.stringify(a.possible)!==JSON.stringify(b.possible)||!a.possible.includes(truth))throw Error('Partial revision mismatch');
    partialChecks++;
   }
  }
  if(i%bruteEvery===0){
   const domain=[...table.named,...novel],actual={},seen=new Set();
   function visit(k){
    if(k===table.ids.length){seen.add(check(actual));bruteChecks++;return;}
    for(const o of domain){actual[table.ids[k]]=o;visit(k+1);}
   }
   visit(0);
   if(JSON.stringify([...seen].sort())!==JSON.stringify(summary.possible))throw Error('Brute-force outcome mismatch');
  }
  if(prior!==JSON.stringify(ep.input))throw Error('Input mutated');
  canonicalWorlds+=table.worlds.length;cartesianWorlds+=table.cartesianCount;
  rows.push({episode:ep.id,canonical:table.worlds.length,cartesian:table.cartesianCount,assessment:summary.assessment,possible:summary.possible});
 }
 return {protocol:'assumption-canonical-v1',synthetic:true,scenarios:episodes.length,canonicalWorlds,cartesianWorlds,bruteChecks,fullChecks,partialChecks,labelChecks,rows,caveat:'Three disputed identities, audit-only lifecycle, exact equivalence of anonymous-origin names within this synthetic engine. Canonical worlds are not equiprobable; old probability planner is not used. Partial resolutions rebuild the table.'};
}
