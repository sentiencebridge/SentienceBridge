// Deterministic, advisory-only diagnostics. No code execution, edits, or deployments.
export function evaluateArchitecture(state){
 const memory=Array.isArray(state.memory)?state.memory:[];
 const journal=Array.isArray(state.reasoningJournal)?state.reasoningJournal:[];
 const frontier=Array.isArray(state.frontier)?state.frontier:[];
 const searched=Array.isArray(state.searched)?state.searched:[];
 const recall=state.lastRecall;
 const measurements={
  cycle:Number(state.cycle)||0,memoryCount:memory.length,
  researchTopicsCompleted:searched.length,queuedTopics:frontier.filter(t=>!searched.includes(t)).length,
  recallMatches:recall?.evidence?.length??null,
  journalEntries:journal.length,
  unverifiedHypotheses:journal.filter(e=>e?.status==='candidate_requires_verification').length,
  unknownEvidenceEntries:journal.filter(e=>e?.status==='insufficient_evidence').length,
  languageTransitions:Number(state.language?.size)||0,
  neuralTrainingSteps:Number(state.neural?.steps)||0
 };
 const proposals=[];
 const propose=(id,observation,recommendation,test)=>proposals.push({id,observation,recommendation,test,status:'proposed_for_human_review'});
 if(measurements.recallMatches===0)propose('retrieval-coverage','Latest memory retrieval returned zero keyword matches','Benchmark semantic retrieval against keyword retrieval','Evaluate held-out question-to-memory pairs; compare recall and precision');
 if(measurements.unknownEvidenceEntries>0)propose('evidence-coverage',measurements.unknownEvidenceEntries+' journal entries have insufficient evidence','Improve source coverage and evidence validation','Measure supported-answer rate on a fixed benchmark');
 if(measurements.unverifiedHypotheses>0)propose('hypothesis-verification',measurements.unverifiedHypotheses+' hypotheses remain unverified','Add source comparison and contradiction detection','Evaluate against labeled contradictory and corroborating passages');
 if(measurements.languageTransitions<100)propose('language-benchmark','Language transition count is below 100','Benchmark native English question answering before expanding language model','Score answer relevance, abstention, and factual grounding on held-out questions');
 if(measurements.queuedTopics===0)propose('research-frontier','No unsearched research topics remain','Review curiosity question generation and topic selection','Confirm new questions are nonduplicate and answerable');
 return {cycle:measurements.cycle,measurements,proposals:proposals.slice(0,5),note:'Rules-based suggestions only. These are not independent software design discoveries or permission to modify code.'};
}
export function recordAdvice(state){
 const report=evaluateArchitecture(state);
 state.improvementJournal=Array.isArray(state.improvementJournal)?state.improvementJournal:[];
 state.improvementJournal.push(report);
 state.improvementJournal=state.improvementJournal.slice(-50);
 state.lastImprovementAdvice=report;
 return report;
}
