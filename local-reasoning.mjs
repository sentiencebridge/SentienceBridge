import {concepts,related} from './associative-learning.mjs';
export function investigate(state,question){
 const terms=concepts(question), records=[...(state.archive||[]),...(state.memory||[]).filter(m=>['observation','research'].includes(m.type))];
 const unique=[...new Map(records.map(m=>[m.text,m])).values()];
 const evidence=unique.map(m=>{const words=new Set(concepts(m.text));return {text:m.text,score:terms.filter(t=>words.has(t)).length}}).filter(m=>m.score>0).sort((a,b)=>b.score-a.score).slice(0,5);
 const covered=new Set(evidence.flatMap(m=>concepts(m.text)));
 const missing=terms.filter(t=>!covered.has(t));
 const associations=terms.flatMap(t=>related(state.graph||{},t).map(x=>({from:t,to:x.word,count:x.count}))).filter(x=>!terms.includes(x.to)).sort((a,b)=>b.count-a.count).slice(0,5);
 return {question,evidence,missing,associations,hypothesis:associations.length?'Investigate whether '+associations[0].from+' is meaningfully related to '+associations[0].to+'.':null,researchTopic:missing[0]||terms[0]||null,limitation:'Word overlap and co-occurrence are not proof. Evidence may be incorrect or contradictory; no semantic verification performed.'};
}
