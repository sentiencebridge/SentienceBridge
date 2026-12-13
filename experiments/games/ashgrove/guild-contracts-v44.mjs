// V44 offline guild contracts: deterministic goals based on actual game state, no network or AI claims.
import {dist} from './engine-v41.mjs';
export const CONTRACTS=Object.freeze([
 Object.freeze({id:'provisioner',name:'Village provisions',metric:'cooking',goal:50,reward:12}),
 Object.freeze({id:'bowyer',name:'Ranger supplies',metric:'fletching',goal:60,reward:15}),
 Object.freeze({id:'apothecary',name:'Medicinal garden',metric:'farming',goal:60,reward:15})
]);
export function guildStatus(s){return CONTRACTS.map(c=>({...c,progress:Math.min(c.goal,Math.max(0,s.player.xp[c.metric]||0)),claimed:s.events.some(x=>x==='Guild contract: '+c.id)}));}
// Claims are deliberately preview-only: no permanent currency or XP until save schema migration.
export function previewContract(s,id){const c=CONTRACTS.find(x=>x.id===id);if(!c||!s?.player||s.ended||s.arena||dist(s.player,s.npc)>3)return null;const progress=s.player.xp[c.metric];return Object.freeze({id,ready:Number.isFinite(progress)&&progress>=c.goal,progress:Math.min(c.goal,Math.max(0,progress||0)),goal:c.goal,rewardPreview:c.reward,authority:false});}
