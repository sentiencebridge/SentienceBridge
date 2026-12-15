// Optional finite pattern puzzle. No network, persistent data or progression credit.
const rules=Object.freeze({fibonacci:(a,b)=>a+b,arithmetic:(a,b)=>2*b-a,geometric:(a,b)=>2*b,affine:(a,b)=>2*b+1,affine_second:(a,b)=>a+b+1,alternating:(a,b,i)=>i%2===0?b+2:2*b,period_three:(a,b,i)=>i%3===0?b+3:i%3===1?2*b:b+a});
export function patternPuzzle(seed=1,kind='fibonacci'){
 if(!Number.isSafeInteger(seed)||seed<0||seed>4294967295||!Object.hasOwn(rules,kind))return null;
 let n=seed>>>0;const pick=()=>{n=(Math.imul(n,1664525)+1013904223)>>>0;return 1+n%7};
 let a=pick(),b=kind==='geometric'?a*2:kind==='affine'?a*2+1:a+pick();const values=[a,b];while(values.length<7)values.push(rules[kind](values.at(-2),values.at(-1),values.length));
 return Object.freeze({kind,seed,shown:Object.freeze(values.slice(0,6)),answer:values[6]})
}
export function checkPattern(p,input){if(!p||typeof input!=='string'||!/^\s*-?\d{1,9}\s*$/.test(input))return null;const q=patternPuzzle(p.seed,p.kind);if(!q||JSON.stringify(q)!==JSON.stringify(p))return null;return Object.freeze({correct:Number(input)===q.answer,answer:q.answer,progressionCredit:0})}

// Deterministic multi-round practice without minting persistent progression.
export function practiceRound(seed,kinds){if(!Number.isSafeInteger(seed)||seed<0||seed>4294967295||!Array.isArray(kinds)||kinds.length<2||kinds.length>8||new Set(kinds).size!==kinds.length||!kinds.every(k=>Object.hasOwn(rules,k)))return null;return Object.freeze({seed,kinds:Object.freeze(kinds.slice()),puzzles:Object.freeze(kinds.map((k,i)=>patternPuzzle((seed+Math.imul(i,2654435761))>>>0,k))),progressionCredit:0})}
export function reviewPractice(round,answers){if(!round||!Array.isArray(answers))return null;const expected=practiceRound(round.seed,round.kinds);if(!expected||JSON.stringify(expected)!==JSON.stringify(round)||answers.length!==expected.puzzles.length)return null;const rows=expected.puzzles.map((p,i)=>checkPattern(p,answers[i]));if(rows.some(x=>!x))return null;return Object.freeze({correct:rows.filter(x=>x.correct).length,total:rows.length,rows:Object.freeze(rows),progressionCredit:0})}

export function retryMisses(round,answers){
 const review=reviewPractice(round,answers);if(!review)return null
 const missed=round.kinds.filter((k,i)=>!review.rows[i].correct)
 return missed.length?practiceRound((round.seed+1)>>>0,missed):Object.freeze({complete:true,progressionCredit:0})
}