import {questProgress} from './quest-save-v54.mjs';
import {dist} from './engine-v41.mjs';
const chapters=new WeakMap();
export function campaign(state){if(!chapters.has(state))chapters.set(state,questProgress(state));return chapters.get(state)}
// Camp supplies are earned in-game. No free health during combat or arena.
export function campRest(state){const p=state?.player;if(!p||state.ended||state.arena||dist(p,state.camp)>2.5||state.enemies.some(e=>e.hp>0&&dist(p,e)<8)||p.cookedFish<1||p.hp>=100&&p.mana>=50)return false;p.cookedFish--;p.hp=Math.min(100,p.hp+30);p.mana=Math.min(50,p.mana+15);return true}
export function campaignSummary(state){return campaign(state).status().map(r=>({id:r.id,title:({grove:'Protect the grove',survey:'Discover the landmarks',artisan:'Forge two upgrades'})[r.id],state:r.claimed?'Completed':!r.unlocked?'Locked':r.ready?'Return to Mira':'In progress'}))}
