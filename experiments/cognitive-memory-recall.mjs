// Deterministic, read-only retrieval over Cognitive Lab's persisted memory snapshot.
// Retrieval scores are relevance heuristics, not evidence of comprehension.
const words = s => String(s ?? '').toLowerCase().match(/[a-z0-9]+/g) ?? [];
const stop = new Set(['the','and','for','with','that','this','from','what','have','about','into','were','their','does','how','are','was','has','its','you','your']);
const terms = s => [...new Set(words(s).filter(w => w.length > 2 && !stop.has(w)))];
export function recall(snapshot, question, {limit=5, minimumScore=1}={}) {
  if (!snapshot || !Array.isArray(snapshot.memory) || !String(question ?? '').trim()) return [];
  const query = terms(question);
  if (!query.length) return [];
  const results = snapshot.memory.flatMap((item,index) => {
    if (!item || typeof item.text !== 'string') return [];
    const textTerms = new Set(terms(item.text));
    const matched = query.filter(w => textTerms.has(w));
    const score = matched.length;
    return score >= minimumScore ? [{index, text:item.text, source:item.source ?? null, time:item.time ?? null, score, matched}] : [];
  });
  return results.sort((a,b)=>b.score-a.score || b.index-a.index).slice(0,Math.max(0,Math.min(20,Math.floor(limit)||0)));
}
export function reflectOnMemory(snapshot, question, options) {
  const evidence = recall(snapshot,question,options);
  return {question:String(question), evidence, status:evidence.length?'matching_memories_found':'no_matching_memories', note:'Keyword matches only; no claim of understanding or factual verification.'};
}
