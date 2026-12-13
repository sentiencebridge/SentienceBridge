import {challenge} from './challenge-v3.mjs';
// Player opts into a suggested difficulty; never automatically changes an active world.
export function suggestedBand(history){
 if(!Array.isArray(history)||history.length<2||history.length>5)return 'standard';
 if(history.some(r=>!r||!Number.isSafeInteger(r.moves)||!Number.isSafeInteger(r.optimal)||r.optimal<1||r.moves<r.optimal||!Number.isSafeInteger(r.hints)||r.hints<0||!Number.isSafeInteger(r.undos)||r.undos<0))return 'standard';
 const ratios=history.map(r=>r.moves/r.optimal);
 if(ratios.every(x=>x<=1.2)&&history.every(r=>r.hints===0&&r.undos===0))return 'expert';
 if(ratios.every(x=>x>=1.8)||history.every(r=>r.hints>=3))return 'relaxed';
 return 'standard';
}
export function suggestedChallenge(seed,history){return challenge(seed,suggestedBand(history));}
