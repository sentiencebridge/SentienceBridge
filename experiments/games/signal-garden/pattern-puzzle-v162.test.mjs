import './pattern-puzzle-v161.test.mjs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {practiceHint,coaching} from './pattern-puzzle-v162.mjs';
import {practiceRound} from './pattern-puzzle-v148.mjs';
const kinds=['fibonacci','arithmetic','geometric','affine','affine_second','alternating','period_three'];
test('worked hints cover all seven families with no award or next-answer field',()=>{
 for(let i=0;i<128;i++){
  const round=practiceRound(i,kinds);
  for(const p of round.puzzles){
   const h=practiceHint(p);assert.ok(h.hint.length>20);assert.equal(h.progressionCredit,0);
   assert.equal('answer' in h,false);assert.equal(practiceHint({...p,answer:-1}),null);
  }
 }
});
test('give feedback only for missed items',()=>{
 const round=practiceRound(9,kinds);
 const r=coaching(round,round.puzzles.map((p,i)=>i?'0':String(p.answer)));
 assert.equal(r.correct,1);assert.equal(r.hints[0],null);assert.equal(r.hints.filter(Boolean).length,6);
 assert.equal(coaching(round,['invalid']),null);assert.equal(r.progressionCredit,0);
});
