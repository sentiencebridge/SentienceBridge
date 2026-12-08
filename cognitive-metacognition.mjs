// Evidence-aware, bounded research planning. Heuristics, not consciousness or calibrated confidence.
import {recall} from './cognitive-memory-recall.mjs';
const clean=s=>String(s??'').replace(/[\r\n\t]+/g,' ').trim().slice(0,150);
export function reflectAndPlan(state,{maxQuestions=3}={}){
 const memory=Array.isArray(state.memory)?state.memory:[];
 const searched=new Set(Array.isArray(state.searched)?state.searched:[]);
 const frontier=Array.isArray(state.frontier)?state.frontier:[];
 const topic=frontier.find(t=>typeof t==='string'&&!searched.has(t))??null;
 const evidence=topic?recall(state,topic,{limit:5}):[];
 const questions=[];
 if(topic){
   const label=clean(topic);
   if(!evidence.length)questions.push({question:'What is '+label+'?',reason:'No keyword-matching memory evidence',evidenceSources:[]});
   else questions.push({question:'What evidence supports competing explanations of '+label+'?',reason:'Related memories exist; independent verification needed',evidenceSources:evidence.map(e=>e.source).filter(Boolean)});
 }
 const last=memory.at(-1);
 if(last?.text&&questions.length<maxQuestions){
   const title=clean(last.text.split(':')[0]);
   if(title&&title.toLowerCase()!==String(topic??'').toLowerCase())questions.push({question:'What are the limitations of '+title+'?',reason:'Review a recent research topic',evidenceSources:last.source?[last.source]:[]});
 }
 return {cycle:(Number(state.cycle)||0)+1,topic,evidenceCount:evidence.length,assessment:evidence.length?'related_evidence_found_not_verified':'insufficient_retrieved_evidence',questions:questions.slice(0,Math.max(0,Math.min(3,maxQuestions))),note:'Questions and assessments are heuristics, not subjective experience or verified truth.'};
}
export function addCuriosity(state,reflection,{maxNew=1}={}){
 state.frontier??=[];
 const searched=new Set(state.searched??[]);
 let added=0;
 for(const item of reflection.questions??[]){
   const q=clean(item.question);
   if(!q||q.length>150||state.frontier.length>=1000||added>=maxNew)break;
   if(!state.frontier.includes(q)&&!searched.has(q)){state.frontier.push(q);added++;}
 }
 return added;
}
