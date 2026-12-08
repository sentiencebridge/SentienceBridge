import {answerQuestion} from './cognitive-native-qa.mjs';
// Fixed fixtures prevent an apparent improvement from merely memorizing live answers.
export function benchmarkNativeQA(){
 const state={memory:[{text:'Photosynthesis converts light energy into chemical energy in plants.',source:'fixture:biology'}],lastReasoning:{limitations:['Evidence has not been independently verified.']},lastImprovementAdvice:{proposals:[{recommendation:'Test semantic retrieval',observation:'Keyword recall missed related terms',test:'Compare held-out recall scores'}]}};
 const cases=[
  {question:'What does photosynthesis convert?',status:'retrieved_not_verified',contains:'light energy',source:'fixture:biology'},
  {question:'What is the population of Mars?',status:'insufficient_evidence',contains:'do not have matching evidence'},
  {question:'What should we improve next?',status:'diagnostic_recommendation',contains:'Test semantic retrieval'},
  {question:'What are you uncertain about?',status:'uncertainty_report',contains:'independently verified'}
 ];
 const results=cases.map(c=>{const response=answerQuestion(state,c.question);return {question:c.question,passed:response.status===c.status&&response.answer.includes(c.contains)&&(!c.source||response.sources.includes(c.source)),status:response.status};});
 return {total:results.length,passed:results.filter(r=>r.passed).length,results,note:'Small deterministic regression fixture, not a general intelligence or language fluency score.'};
}
