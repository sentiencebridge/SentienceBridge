import {recall} from './npc-observation-v46.mjs';
// Deterministic, memory-conditioned dialogue intent; not a neural agent.
export function plan(history,actor,now,world){const recent=recall(history,actor,now);if(!world||world.inCombat===true)return 'seek_safety';if(world.questAvailable===true&&!recent.some(e=>e.kind==='quest'))return 'offer_quest';if(world.shopOpen===true&&recent.some(e=>e.kind==='trade'))return 'welcome_returning_customer';return recent.length?'welcome_back':'introduce';}
