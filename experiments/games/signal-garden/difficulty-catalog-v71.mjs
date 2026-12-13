import {newGame,move} from './engine.mjs';
import {solve} from './solver-v2.mjs';
// Deterministic bounded catalog: shortest solution is a proxy, not measured player difficulty.
export function catalog(seed,count=24){if(!Number.isSafeInteger(seed)||seed<0||seed>4294967295||!Number.isSafeInteger(count)||count<1||count>64)throw Error('invalid catalog');const out=[];for(let i=0;i<count;i++){const s=(seed+i)>>>0,g=newGame(s),route=solve(g);if(!route||!route.reduce(move,g).won)throw Error('unsolvable');out.push({seed:s,moves:route.length});}return out.sort((a,b)=>a.moves-b.moves||a.seed-b.seed);}
export function choices(seed){const c=catalog(seed);return {easy:c[0],medium:c[Math.floor(c.length/2)],hard:c[c.length-1]};}
