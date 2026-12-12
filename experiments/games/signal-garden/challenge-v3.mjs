import {newGame} from './engine.mjs';
import {difficulty} from './solver-v2.mjs';
export const bands=Object.freeze({relaxed:[16,20],standard:[21,28],expert:[29,44]});
// Deterministic bounded search; no endless generation or misleading fallback.
export function challenge(seed,band,maxAttempts=96){
 if(!Number.isInteger(seed)||seed<0||seed>4294967295||!Object.hasOwn(bands,band)||!Number.isInteger(maxAttempts)||maxAttempts<1||maxAttempts>96)throw Error('Invalid challenge request');
 const [lo,hi]=bands[band];
 for(let i=0;i<maxAttempts;i++){const g=newGame((seed+i)>>>0),moves=difficulty(g);if(moves!==null&&moves>=lo&&moves<=hi)return {game:g,moves,attempts:i+1,band};}
 return null;
}
