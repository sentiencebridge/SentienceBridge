import assert from 'node:assert/strict';
import {learn,related} from './associative-learning.mjs';
import {train,predict} from './neural-learning.mjs';
import {learnLanguage,generate} from './language-learning.mjs';
import {investigate} from './local-reasoning.mjs';
import {generateQuestions,reviewClaims,updateReflection} from './cognitive-curiosity.mjs';
const graph={};learn(graph,'beauty inspires art');learn(graph,'beauty inspires nature');assert.equal(related(graph,'beauty').find(x=>x.word==='inspires').count,2);
let seed=42;const rng=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
const net={};for(let i=0;i<100;i++)train(net,['beauty','art','nature'],rng);assert.ok(net.steps>0);assert.ok(Number.isFinite(net.loss));assert.ok(predict(net,'beauty').every(x=>Number.isFinite(x.score)));assert.deepEqual(predict(JSON.parse(JSON.stringify(net)),'beauty'),predict(net,'beauty'));
const language={};learnLanguage(language,'beauty inspires art.');assert.equal(generate(language,'beauty',()=>0),'Beauty inspires art.');
const result=investigate({graph,memory:[{type:'observation',text:'beauty inspires art'}]},'beauty astronomy');assert.equal(result.evidence.length,1);assert.ok(result.missing.includes('astronomy'));
console.log('Cognitive engine smoke tests passed');

const mem=[{text:'Curiosity explores memory'},{text:'Memory supports learning'}];
assert.ok(generateQuestions(mem,['memory']).every(q=>q.topic!=='memory'));
assert.deepEqual(generateQuestions([]),[]);
assert.equal(reviewClaims([{text:'Memory supports learning'}],[{text:'Learning and memory'}])[0].status,'needs_evaluation');
const state={memory:mem,searched:[]};updateReflection(state,mem);assert.equal(state.reflection.claims.length,2);assert.ok(state.reflection.questions.length>0);
console.log('Curiosity and reflection tests passed');
