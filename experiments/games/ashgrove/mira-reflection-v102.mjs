import {relationship} from './relationship-v57.mjs';import {miraAdvice} from './mira-advice-v58.mjs';import {dist} from './engine-v41.mjs';
// Authored, world-grounded dialogue, not a neural reasoning or private-memory claim.
export function reflectMira(s,topic){if(!s?.player||!s.npc||s.ended||s.arena||dist(s.player,s.npc)>=3)return null;
 const r=relationship(s);let text;
 if(topic==='memory'){const known={listen:'you listened to me',supplies:'you shared supplies',scout:'you reported a discovery'};text=r.choices.length?'Mira: I remember that '+r.choices.map(k=>known[k]).join(', and ')+'.':'Mira: We have not shared a conversation yet.'}
 else if(topic==='quest'){text=s.npc.quest==='complete'?'Mira: Our quest is complete.':s.npc.quest==='active'?'Mira: '+(s.player.kills>=3?'Return to me to complete our quest.':'You have '+Math.max(0,3-s.player.kills)+' undead remaining for our quest.'):'Mira: Speak with me to begin our quest.'}
 else if(topic==='advice')text=miraAdvice(s)?.text;else return null;
 return text?Object.freeze({text,topic,authority:false,training_allowed:false}):null}
