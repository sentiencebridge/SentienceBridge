import test from 'node:test';import assert from 'node:assert/strict';import {explainSuggestionV39 as e} from './adaptive-explanation-v39.mjs';
const row=(moves=20,hints=0)=>({moves,optimal:20,hints,undos:0});
test('explanations separate insufficient, mixed, and supported evidence',()=>{assert.equal(e([row()]).samples,0);assert.match(e([row(),row(40)]).reason,/do not consistently/);assert.equal(e([row(),row()]).band,'expert');assert.match(e([row(40),row(41)]).reason,/1.8/);assert.match(e([row(20,3),row(20,4)]).reason,/hints/);assert.ok(e([row(),row()]).optional);});
