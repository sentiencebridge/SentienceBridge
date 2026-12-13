import {dist} from './engine-v41.mjs';
const records=new WeakMap();
const choices=Object.freeze({supplies:'Mira: Thank you for sharing supplies. The grove can endure another night.',scout:'Mira: Your scouting helped us prepare for danger.',listen:'Mira: It is good to have someone listen.'});
function ledger(s){if(!records.has(s))records.set(s,{trust:0,choices:[]});return records.get(s)}
export function relationship(s){const r=ledger(s);return {trust:r.trust,choices:r.choices.slice(),title:r.trust>=3?'Trusted ally':r.trust>=1?'Acquaintance':'Stranger'}}
export function chooseConversation(s,id){if(!s?.player||s.ended||s.arena||dist(s.player,s.npc)>=3||!Object.hasOwn(choices,id))return null;const r=ledger(s);if(r.choices.includes(id))return null;
 if(id==='supplies'){if(s.player.herbs<1)return null;s.player.herbs--;r.trust+=2}
 if(id==='scout'){if(s.discoveries.length<1)return null;r.trust+=2}
 if(id==='listen'){r.trust+=1}
 r.choices.push(id);return choices[id]}
 // Local relationship checkpoint, deliberately distinct from private/core memory. No reward or inventory changes on restore.
export function saveRelationship(s,storage,profile){if(s.arena||typeof profile!=='string'||!profile||profile.length>64)return false;try{storage.setItem('ashgrove-relationship-v57:'+profile,JSON.stringify({v:1,seed:s.seed,...relationship(s)}));return true}catch{return false}}
export function resumeRelationship(s,storage,profile){if(s.arena||typeof profile!=='string'||!profile||profile.length>64)return false;try{const x=JSON.parse(storage.getItem('ashgrove-relationship-v57:'+profile));if(x?.v!==1||x.seed!==s.seed||!Array.isArray(x.choices)||x.choices.length>3||new Set(x.choices).size!==x.choices.length||x.choices.some(k=>!Object.hasOwn(choices,k)))return false;const trust=x.choices.reduce((a,k)=>a+(k==='listen'?1:2),0);if(trust!==x.trust)return false;records.set(s,{trust,choices:x.choices.slice()});return true}catch{return false}}
