// Deterministic, local English question answering. No remote model calls.
const words = s => (String(s||'').toLowerCase().match(/[a-z0-9]+/g)||[]);
const stop = new Set(['what','did','you','about','the','a','an','is','are','of','to','and','in','on','for','tell','me','have','learned','learn','know','today','recently','please','that','it','why','do','your','was']);
function isConversationTranscript(text) {
  const t = String(text || '').trim();
  // Catch Owner:, Cognitive Lab:, Athena:, and common conversation wrappers
  if (/^Owner:/i.test(t)) return true;
  if (/Cognitive Lab:/i.test(t)) return true;
  if (/Athena:/i.test(t)) return true;
  if (/^"?Owner:/i.test(t)) return true;
  if (/My stored research includes: Owner:/i.test(t)) return true;
  // Short generic replies that are not research
  if (t.length < 80 && /I can answer questions about/i.test(t)) return true;
  return false;
}
export function understand(question, context={}) {
 const q=String(question||'').trim().slice(0,500);
 const lower=q.toLowerCase();
 const intent=/\b(open question|open questions|curiosity|unanswered|what are you researching|knowledge gap)\b/.test(lower)?'curiosity':
   /\b(workspace|broadcast|shared|global)\b/.test(lower)?'workspace':
   /\b(self|yourself|existence|conscious|sentien|reflect|identity|who are you|what are you)\b/.test(lower)?'self':
   /\b(improv|architecture|structure|recommend)\w*/.test(lower)?'improvement':
   /\b(uncertain|unknown|not sure)\b/.test(lower)?'uncertainty':
   'memory';
 let terms=words(q).filter(w=>!stop.has(w)&&w.length>2);
 if(/\b(that|it|topic)\b/.test(lower)&&context.lastTerms?.length)terms=context.lastTerms;
 return {intent,terms:[...new Set(terms)].slice(0,12),question:q};
}
function excerpt(s){return String(s||'').replace(/\s+/g,' ').slice(0,350)}
export function answer(state,question,context={}){
 const parsed=understand(question,context);
 const next={lastTerms:parsed.terms,lastIntent:parsed.intent};

 if(parsed.intent==='curiosity'){
  const qs = Array.isArray(state?.openQuestions) ? state.openQuestions : [];
  if(!qs.length) return {text:'I currently have no open questions.',sources:[],known:false,context:next};
  const active = qs.filter(q => q.outcome !== 'resolved').slice(0, 5);
  const summary = active.map(q => `${q.text.slice(0,100)} (${q.outcome||'pending'}, attempts: ${q.attempts||0})`).join(' | ');
  return {text:`Open questions (${qs.length} total): ${summary}`,sources:[{type:'open-questions'}],known:true,context:next};
 }

 if(parsed.intent==='workspace'){
  const ws = Array.isArray(state?.workspace) ? state.workspace : [];
  if(!ws.length) return {text:'The shared workspace is currently empty.',sources:[],known:false,context:next};
  const recent = ws.slice(-5);
  const summary = recent.map(e => `[${e.source}] ${e.message}`).join(' | ');
  return {text:`Recent workspace broadcasts (${ws.length} total): ${summary}`,sources:[{type:'workspace'}],known:true,context:next};
 }

 if(parsed.intent==='self'){
  const model=state?.selfModel;
  const reflection=state?.lastSelfReflection || model?.lastSelfReflection;
  if(model || reflection){
   const parts=[];
   if(model){
    parts.push(`Self-model: ${model.identity||'cognitive system'}, cycle ${model.currentCycle??'?'}, ${model.memoryCount??0} memories.`);
    if(Array.isArray(model.limits)) parts.push('Limits: '+model.limits.join(', ')+'.');
    if(Array.isArray(model.uncertainties)&&model.uncertainties.length) parts.push('Current uncertainties: '+model.uncertainties.slice(0,3).join('; ')+'.');
   }
   if(reflection?.statements){
    parts.push('Latest self-reflection: '+reflection.statements.slice(0,2).join(' '));
   }
   return {text:parts.join(' '),sources:[{type:'self-model'}],known:true,context:next};
  }
  return {text:'I do not yet have a stored self-model or self-reflection in this snapshot.',sources:[],known:false,context:next};
 }

 if(parsed.intent==='improvement'){
  const report=state?.lastImprovement||state?.lastAdvice||state?.improvementJournal?.at?.(-1);
  return {text:report?'My latest improvement report says: '+excerpt(JSON.stringify(report)):'I do not have a verified improvement recommendation available.',sources:[],known:!!report,context:next};
 }

 // Memory search — skip conversation transcripts
 const entries=Array.isArray(state?.memory)?state.memory:[];
 const researchMemories = entries.filter(m => !isConversationTranscript(m.text));
 const scored=researchMemories.map((m,i)=>({m,i,score:parsed.terms.reduce((n,t)=>n+(words(m.text).includes(t)?1:0),0)})).filter(x=>x.score>0).sort((a,b)=>b.score-a.score||b.i-a.i).slice(0,3);
 if(!scored.length || parsed.terms.length === 0){
  return {
   text:'I cannot find supporting information in my stored memories for that question.',
   sources:[],
   known:false,
   context:next,
   suggestedOpenQuestion: parsed.question
  };
 }
 const sources=scored.map(x=>({index:x.i,url:typeof x.m.source==='string'?x.m.source:null}));
 return {text:'My stored research includes: '+scored.map(x=>excerpt(x.m.text)).join(' '),sources,known:true,context:next};
}
export function converse(state,question,session={}){
 const result=answer(state,question,session.context||{});
 return {...result,session:{context:result.context,turns:Math.min(20,(session.turns||0)+1)}};
}
export function benchmark(state,cases){
 const results=cases.map(c=>{const r=answer(state,c.question);return {question:c.question,expectedKnown:c.known,actualKnown:r.known,pass:r.known===c.known}});
 const passed=results.filter(r=>r.pass).length;
 return {passed,total:results.length,accuracy:results.length?passed/results.length:null,results};
}
export function suggestLanguageImprovement(report){
 if(!report?.total)return {recommendation:'Collect labeled question-answer test cases before assessing language quality.'};
 if(report.accuracy<0.8)return {recommendation:'Improve intent recognition and memory retrieval; rerun the same held-out questions.',observedAccuracy:report.accuracy};
 return {recommendation:'Expand the held-out benchmark with paraphrases and follow-up questions.',observedAccuracy:report.accuracy};
}
