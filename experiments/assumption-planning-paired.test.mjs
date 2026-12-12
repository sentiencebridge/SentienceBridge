import test from 'node:test';import assert from 'node:assert/strict';import {paired} from './assumption-planning-paired.mjs';
test('constant paired improvement',()=>{const r=paired([{id:1,mode:'a',utility:0},{id:1,mode:'b',utility:1},{id:2,mode:'a',utility:2},{id:2,mode:'b',utility:3}],'mode','a','b');assert.equal(r.mean,1);assert.deepEqual(r.interval,[1,1]);});
test('missing or repeated pair rejected',()=>{assert.throws(()=>paired([{id:1,mode:'a',utility:0}],'mode','a','b'));});
