// Auditable evidence ledger: candidate hypotheses, not verified conclusions.
import {recall} from './cognitive-memory-recall.mjs';
export function reasonAndJournal(state,{limit=3}={}){
 const topic=state.lastReflection?.topic??state.lastRecall?.topic??null;
 const matches=topic?recall(state,topic,{limit:Math.max(0,Math.min(5,limit))}):[];
 const sources=[...new Set(matches.map(m=>m.source).filter(Boolean))];
 const entry={
   cycle:state.cycle+1,topic,
   hypothesis:topic?'Research about '+topic+' may be relevant to this question.':null,
   status:matches.length?'candidate_requires_verification':'insufficient_evidence',
   supportingSources:sources,
   conflictingSources:[],
   limitations:['Keyword relevance does not establish factual support.','No independent contradiction check has been performed.'],
   nextQuestion:state.lastReflection?.questions?.[0]?.question??null
 };
 state.reasoningJournal=Array.isArray(state.reasoningJournal)?state.reasoningJournal:[];
 state.reasoningJournal.push(entry);
 state.reasoningJournal=state.reasoningJournal.slice(-100);
 return entry;
}
