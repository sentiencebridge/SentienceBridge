import {relationship} from './relationship-v57.mjs';import {askMira,learnedTopic} from './mira-intent-v103.mjs';import {dist} from './engine-v41.mjs';
// Synthetic training phrases; train a local linear ranking model, retrieve only actual game events.
const keys=['listen','supplies','scout'],descriptions={listen:'you listened to me',supplies:'you shared supplies',scout:'you reported a discovery'};
const rows=[['listen to conversation',0],['heard my story',0],['talked and listened',0],['shared herbs supplies',1],['gave supplies help',1],['donated herbs',1],['reported discovery scouting',2],['found landmark discovery',2],['scouted and reported',2],['listening to your words',0],['gave provisions and food',1],['explored a new place',2]];
const tokens=q=>q.toLowerCase().match(/[a-z]+/g)??[],vocab=[...new Set(rows.flatMap(([q])=>tokens(q)))],weights=keys.map(()=>vocab.map(()=>0));
const feat=q=>vocab.map(w=>Number(tokens(q).includes(w)));
const score=x=>weights.map(w=>w.reduce((s,v,i)=>s+v*x[i],0));
for(let epoch=0;epoch<100;epoch++)for(const [q,y] of rows){const x=feat(q),z=score(x),m=Math.max(...z),e=z.map(v=>Math.exp(v-m)),sum=e.reduce((a,b)=>a+b);for(let j=0;j<3;j++)for(let k=0;k<x.length;k++)weights[j][k]+=.1*((j===y?1:0)-e[j]/sum)*x[k]}
export function rankEpisode(q){if(typeof q!=='string'||q.length>120)return null;const x=feat(q);if(!x.some(Boolean))return null;const z=score(x),order=[0,1,2].sort((a,b)=>z[b]-z[a]);return z[order[0]]-z[order[1]]>=1.5?keys[order[0]]:null}
export function askEpisode(s,q){if(!s?.player||!s.npc||s.arena||s.ended||dist(s.player,s.npc)>=3)return null;const key=rankEpisode(q);if(!key)return askMira(s,q);const found=relationship(s).choices.includes(key);return Object.freeze({text:found?'Mira: I remember that '+descriptions[key]+'.':'Mira: I do not remember that happening.',episode:found?key:null,authority:false,training_allowed:false})}
