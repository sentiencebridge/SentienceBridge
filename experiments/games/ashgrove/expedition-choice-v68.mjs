import {dist} from './engine-v41.mjs';import {relationship} from './relationship-v57.mjs';
// Bounded in-world choice: accept a scout objective or conserve supplies for defense.
const records=new WeakMap();
export function expeditionJournal(s){const q=expeditionStatus(s);if(!q.id)return 'Mira awaits your choice.';if(q.claimed)return q.id==='scout'?'Mira: Your discovery gives the grove hope.':'Mira: The grove is safer because of you.';return q.ready?'Mira: Return to camp; your reward awaits.':q.advice;}
export function expeditionChoice(s){return records.get(s)??null}
export function chooseExpedition(s,id){if(id==='defend'&&s?.enemies?.every(e=>e.hp<=0))return false;if(!s?.player||s.ended||s.arena||dist(s.player,s.npc)>=3||relationship(s).trust<1||records.has(s)||!['scout','defend'].includes(id))return false;records.set(s,Object.freeze({id,start:s.discoveries.length,known:Object.freeze([...new Set(s.discoveries)]),claimed:false,startingEnemies:s.enemies.filter(e=>e.hp>0).length,reward:id==='scout'?5:8}));return true}
export function expeditionStatus(s){const q=records.get(s);if(!q)return {text:'Earn Mira’s trust to choose an expedition.'};const ready=q.id==='scout'?s.discoveries.some(id=>!q.known.includes(id)):q.startingEnemies>0&&s.enemies.every(e=>e.hp<=0);return {...q,ready,advice:q.id==='scout'?'Mira: Discover a new landmark, then return safely.':'Mira: Protect the grove, then return to me.',text:q.claimed?'Expedition complete':ready?'Return to Mira to claim your reward':q.id==='scout'?'Scout a new landmark':`Defeat remaining undead (${s.enemies.filter(e=>e.hp>0).length} left)`}}
export function claimExpedition(s){const q=expeditionStatus(s);if(!q.id||!q.ready||q.claimed||s.ended||s.arena||dist(s.player,s.npc)>=3)return false;s.player.gold+=q.reward;records.set(s,Object.freeze({...records.get(s),claimed:true}));return true}

export function expeditionEpilogue(s){const q=expeditionStatus(s);if(!q.claimed)return null;return q.id==='scout'?{title:'Beyond the grove',text:'Mira marks your discovery in the journal. Explore the remaining landmarks.'}:{title:'A safer grove',text:'Mira thanks you for defending the camp. Gather supplies before your next battle.'}}

export function explorationHint(s,landmarks){const q=expeditionStatus(s);if(q.id!=='scout'||q.claimed||q.ready)return '';const remaining=landmarks.filter(x=>!s.discoveries.includes(x.id));return remaining.length?'Mira: Unexplored — '+remaining.map(x=>x.name).join(', '):'Mira: All known landmarks have been found.'}

export function nextExpedition(s,landmarks){const q=expeditionStatus(s);if(!q.claimed)return null;const remaining=landmarks.filter(x=>!s.discoveries.includes(x.id));return {title:remaining.length?'Survey the frontier':'Return to camp',remaining:remaining.length,description:remaining.length?'Mira suggests exploring '+remaining.map(x=>x.name).join(', ')+'.':'Mira thanks you for charting the region.'}}

const frontier=new WeakMap();
export function frontierStatus(s,landmarks){const q=frontier.get(s);if(!q)return {available:!!expeditionStatus(s).claimed&&landmarks.some(x=>!s.discoveries.includes(x.id)),text:'Ask Mira to survey a remaining landmark.'};const ready=s.discoveries.includes(q.target);return {...q,ready,text:q.claimed?'Frontier survey complete':ready?'Return to Mira to report your survey':'Survey '+q.name}}
export function acceptFrontier(s,landmarks){if(!expeditionStatus(s).claimed||frontier.has(s)||s.ended||s.arena||dist(s.player,s.npc)>=3)return false;const target=landmarks.find(x=>!s.discoveries.includes(x.id));if(!target)return false;frontier.set(s,Object.freeze({target:target.id,name:target.name,claimed:false}));return true}
export function claimFrontier(s,landmarks){const q=frontierStatus(s,landmarks);if(!q.target||!q.ready||q.claimed||s.ended||s.arena||dist(s.player,s.npc)>=3)return false;s.player.gold+=4;frontier.set(s,Object.freeze({...frontier.get(s),claimed:true}));return true}

// Complete the survey chain by discovering remaining landmarks and returning to camp.
const completedTrail=new WeakSet();
export function trailStatus(s,landmarks){const survey=frontierStatus(s,landmarks);const left=landmarks.filter(q=>!s.discoveries.includes(q.id));const complete=completedTrail.has(s);const ready=!!survey.claimed&&!left.length&&!complete;return {ready,complete,left:left.length,text:complete?'Mira: You have charted the frontier.':!survey.claimed?'Finish the frontier survey first.':left.length?'Chart '+left.map(q=>q.name).join(', '):'Return to Mira to complete the trail.'}}
export function finishTrail(s,landmarks){if(!trailStatus(s,landmarks).ready||s.ended||s.arena||dist(s.player,s.npc)>=3)return false;completedTrail.add(s);s.player.gold+=6;return true}
