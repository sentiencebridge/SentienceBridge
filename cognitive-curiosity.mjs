// Bounded, deterministic curiosity and reflection over persisted research records.
// No network calls, external APIs, or writes to private storage.
const stop=new Set('about after again their there which would could should these those where while through because being have with from that this what when then into your they them were been also more some than each over under'.split(' '));
const words=t=>(String(t||'').toLowerCase().match(/[a-z]{4,}/g)||[]).filter(w=>!stop.has(w));
export function generateQuestions(memory=[],searched=[],limit=3){
 const counts=new Map(), known=new Set(searched.map(t=>String(t).toLowerCase()));
 for(const m of memory.slice(-30))for(const w of words(m.text)){counts.set(w,(counts.get(w)||0)+1)}
 return [...counts].filter(([w])=>!known.has(w)).sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0])).slice(0,Math.max(0,Math.min(10,limit))).map(([topic,count])=>({topic,question:`What evidence would help explain ${topic}, and what remains uncertain?`,priority:Math.min(1,count/Math.max(1,memory.length))}));
}
export function reviewClaims(previous=[],newEvidence=[]){
 return previous.slice(-20).map(claim=>{
  const a=new Set(words(claim.text));const matches=[];
  newEvidence.forEach((m,i)=>{if(words(m.text).some(w=>a.has(w)))matches.push(i)});
  return {claim:claim.text,relatedEvidenceIndices:matches,status:matches.length?'needs_evaluation':'no_related_evidence_found'};
 });
}
export function updateReflection(state,newRecords=[]){
 const questions=generateQuestions(state.memory||[],state.searched||[]);
 const prior=(state.reflection?.claims||[]);
 const reviews=reviewClaims(prior,newRecords);
 state.reflection={questions,claims:(state.memory||[]).slice(-20).map(m=>({text:m.text})),reviews,updated:new Date().toISOString(),limitations:'Keyword overlap does not establish truth, comprehension, or consciousness.'};
 // Keep questions in state only. Do not enqueue or research automatically until reviewed.
 return state.reflection;
}
