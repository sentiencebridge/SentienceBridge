import {patternPuzzle,reviewPractice} from './pattern-puzzle-v148.mjs';

// Give a worked example from the visible sequence. Keep the next value hidden.
export function practiceHint(p){
 if(!p||typeof p.kind!=='string')return null;
 const proof=patternPuzzle(p.seed,p.kind);
 if(!proof||JSON.stringify(p)!==JSON.stringify(proof))return null;
 const [a,b,c,d]=p.shown;
 const hints={
  fibonacci:'Add the two most recent numbers. '+a+' + '+b+' = '+c+'.',
  arithmetic:'Repeat the same increase each time. '+b+' − '+a+' = '+(b-a)+'.',
  geometric:'Double the previous number. '+b+' × 2 = '+c+'.',
  affine:'Double the previous number, then add one. '+b+' × 2 + 1 = '+c+'.',
  affine_second:'Add the previous two numbers and one. '+a+' + '+b+' + 1 = '+c+'.',
  alternating:'Alternate adding two and doubling. '+b+' + 2 = '+c+', then '+c+' × 2 = '+d+'.',
  period_three:'Repeat three moves. Add the last two, add three, then double. '+a+' + '+b+' = '+c+', then '+c+' + 3 = '+d+'.'
 };
 return Object.freeze({hint:hints[p.kind],progressionCredit:0});
}
export function coaching(round,answers){
 const review=reviewPractice(round,answers);
 if(!review)return null;
 const hints=review.rows.map((result,i)=>result.correct?null:practiceHint(round.puzzles[i]));
 return Object.freeze({hints:Object.freeze(hints),correct:review.correct,progressionCredit:0});
}
