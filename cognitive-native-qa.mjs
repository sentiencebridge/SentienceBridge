import {recall} from './cognitive-memory-recall.mjs';
// Extractive, source-grounded English responses; no external language-model service.
const normalize=s=>String(s??'').trim().replace(/\s+/g,' ');
export function answerQuestion(state,question){
 const q=normalize(question);
 if(!q)return {answer:'Please ask a question.',status:'invalid_question',sources:[]};
 if(/what (?:did you|have you) learn/i.test(q)){
  const last=(state?.memory??[]).at(-1);
  if(!last?.text)return {answer:'I have no recorded research to report yet.',status:'insufficient_evidence',sources:[]};
  return {answer:'My latest recorded research says: '+normalize(last.text).slice(0,420),status:'retrieved_not_verified',sources:last.source?[last.source]:[]};
 }
 if(/what should we improve|what.*improv.*next/i.test(q)){
  const proposal=state?.lastImprovementAdvice?.proposals?.[0];
  if(!proposal)return {answer:'I do not have a measured improvement proposal yet.',status:'insufficient_evidence',sources:[]};
  return {answer:'I recommend: '+normalize(proposal.recommendation)+'. Observation: '+normalize(proposal.observation)+'. Suggested test: '+normalize(proposal.test)+'.',status:'diagnostic_recommendation',sources:[]};
 }
 if(/what (?:are you|do you feel) uncertain|what don't you know/i.test(q)){
  const r=state?.lastReasoning;
  return {answer:r?.limitations?.length?'My current reasoning limitations include: '+r.limitations.map(normalize).join(' '):'I cannot verify my knowledge without independent evidence.',status:'uncertainty_report',sources:[]};
 }
 const hits=recall(state,q,{limit:2,minimumScore:1});
 if(!hits.length)return {answer:'I do not have matching evidence in my memory to answer that question.',status:'insufficient_evidence',sources:[]};
 const best=hits[0];
 return {answer:'I found related research, but have not independently verified it: '+normalize(best.text).slice(0,420),status:'retrieved_not_verified',sources:best.source?[best.source]:[]};
}
