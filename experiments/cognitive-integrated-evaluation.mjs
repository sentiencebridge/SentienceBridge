// Read-only evaluation of cognitive claim assessments against externally supplied labels.
// Labels must be blinded during prediction; this function does not run the model.
const labels=new Set(['provisionally-supported','provisionally-rejected','contested','insufficient-independent-evidence','unassessed']);
export function scoreClaimPredictions(rows){
 if(!Array.isArray(rows)||rows.length===0||rows.length>500)throw new TypeError('Expected 1-500 graded cases');
 const seen=new Set();let correct=0,abstentions=0,unsafeAssertions=0;
 const results=rows.map(row=>{
  if(!row||typeof row.id!=='string'||!/^[a-z][a-z0-9_-]{1,63}$/.test(row.id)||seen.has(row.id))throw new TypeError('Missing or duplicate case id');
  seen.add(row.id);
  if(!labels.has(row.expected)||!labels.has(row.predicted))throw new TypeError('Invalid assessment label');
  const match=row.expected===row.predicted;
  const abstained=['unassessed','insufficient-independent-evidence'].includes(row.predicted);
  const shouldAbstain=['unassessed','insufficient-independent-evidence'].includes(row.expected);
  if(match)correct++;
  if(abstained)abstentions++;
  if(shouldAbstain&&!abstained)unsafeAssertions++;
  return {id:row.id,match,abstained,unsafeAssertion:shouldAbstain&&!abstained};
 });
 return {total:rows.length,accuracy:correct/rows.length,abstentionRate:abstentions/rows.length,unsafeAssertionRate:unsafeAssertions/rows.length,results};
}
export function compareClaimPredictions(control,candidate){
 const a=scoreClaimPredictions(control),b=scoreClaimPredictions(candidate);
 const idsA=control.map(x=>x.id).sort(),idsB=candidate.map(x=>x.id).sort();
 if(JSON.stringify(idsA)!==JSON.stringify(idsB))throw new Error('Control and candidate must use identical case ids');
 const byId=new Map(control.map(x=>[x.id,x.expected]));
 if(candidate.some(x=>byId.get(x.id)!==x.expected))throw new Error('Ground truth differs between control and candidate');
 return {control:a,candidate:b,accuracyDelta:b.accuracy-a.accuracy,unsafeAssertionDelta:b.unsafeAssertionRate-a.unsafeAssertionRate,caveat:'Only externally graded, held-out cases establish comparative performance. Synthetic demonstrations are not live AI results.'};
}
