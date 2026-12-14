import {dist} from './engine-v41.mjs';import {relationship} from './relationship-v57.mjs';
// Bounded in-world choice: accept a scout objective or conserve supplies for defense.
const records=new WeakMap();
export function expeditionChoice(s){return records.get(s)??null}
export function chooseExpedition(s,id){if(!s?.player||s.ended||s.arena||dist(s.player,s.npc)>=3||relationship(s).trust<1||records.has(s)||!['scout','defend'].includes(id))return false;records.set(s,Object.freeze({id,start:s.discoveries.length,claimed:false,reward:id==='scout'?5:8}));return true}
export function expeditionStatus(s){const q=records.get(s);if(!q)return {text:'Earn Mira’s trust to choose an expedition.'};const ready=q.id==='scout'?s.discoveries.length>q.start:s.enemies.every(e=>e.hp<=0);return {...q,ready,text:q.claimed?'Expedition complete':ready?'Return to Mira to claim your reward':q.id==='scout'?'Scout a new landmark':`Defeat remaining undead (${s.enemies.filter(e=>e.hp>0).length} left)`}}
export function claimExpedition(s){const q=expeditionStatus(s);if(!q.id||!q.ready||q.claimed||s.ended||s.arena||dist(s.player,s.npc)>=3)return false;s.player.gold+=q.reward;records.set(s,Object.freeze({...records.get(s),claimed:true}));return true}
