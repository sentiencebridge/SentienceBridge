import {challenge} from './challenge-v3.mjs';
// Three deterministic levels; progress in memory only.
const tiers=['relaxed','standard','expert'];
export function campaign(seed){if(!Number.isInteger(seed)||seed<0||seed>4294967295)throw Error('Invalid campaign seed');const levels=tiers.map((band,i)=>challenge((seed+i*4099)>>>0,band));if(levels.some(x=>!x))return null;return {seed,levels,index:0,results:[]};}
export function completeLevel(c,state){if(!c||c.index>=c.levels.length||!state?.game?.won||state.game.seed!==c.levels[c.index].game.seed)return c;return {...c,index:c.index+1,results:[...c.results,{moves:state.game.moves,hints:state.hints,undos:state.undos,optimal:c.levels[c.index].moves}]};}
