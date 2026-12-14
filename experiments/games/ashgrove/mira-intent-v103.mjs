import {reflectMira} from './mira-reflection-v102.mjs';
// Tiny locally trained topic ranker. Synthetic phrases only, no player text retained.
const topics=['memory','quest','advice'];
const rows=[['remember our conversation','memory'],['recall what we talked about','memory'],['remember my help','memory'],['past conversation and memories','memory'],['recall our memories','memory'],['quest progress and objective','quest'],['how is the quest going','quest'],['mission objective remaining','quest'],['report progress on mission','quest'],['remaining quest tasks','quest'],['prepare supplies for battle','advice'],['advice on preparation','advice'],['what should i prepare','advice'],['suggest supplies for expedition','advice'],['give preparation advice','advice']];
const tokenize=q=>q.toLowerCase().match(/[a-z]+/g)??[];
const vocab=[...new Set(rows.flatMap(([q])=>tokenize(q)))];const index=new Map(vocab.map((w,i)=>[w,i]));
const weights=topics.map(()=>Array(vocab.length).fill(0));
function features(q){return [...new Set(tokenize(q).map(w=>index.get(w)).filter(i=>i!==undefined))]}
function scores(f){return weights.map(w=>f.reduce((a,i)=>a+w[i],0))}
for(let epoch=0;epoch<100;epoch++)for(const [q,y] of rows){const f=features(q),z=scores(f),m=Math.max(...z),e=z.map(v=>Math.exp(v-m)),sum=e.reduce((a,b)=>a+b);for(let j=0;j<3;j++)for(const i of f)weights[j][i]+=.12*((topics[j]===y?1:0)-e[j]/sum)}
export function learnedTopic(q){if(typeof q!=='string'||q.length>120)return null;const f=features(q);if(!f.length)return null;const z=scores(f),order=[0,1,2].sort((a,b)=>z[b]-z[a]);return z[order[0]]-z[order[1]]>=1.2?topics[order[0]]:null}
export function askMira(s,q){const topic=learnedTopic(q);return topic?reflectMira(s,topic):null}
