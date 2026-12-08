import assert from 'node:assert/strict';
import {recall,reflectOnMemory} from './cognitive-memory-recall.mjs';
const state={memory:[
 {text:'Aesthetics concerns beauty and art.',source:'https://example.org/a'},
 {text:'Curiosity involves exploration and learning.',source:'https://example.org/b'},
 {text:'Beauty can be studied through aesthetics.',source:'https://example.org/c'}
]};
assert.deepEqual(recall(state,'What have I learned about curiosity?').map(x=>x.index),[1]);
assert.deepEqual(recall(state,'beauty').map(x=>x.index),[2,0]);
assert.equal(recall(state,'quantum mechanics').length,0);
assert.equal(recall(state,'').length,0);
assert.equal(recall({memory:[]},'beauty').length,0);
assert.equal(reflectOnMemory(state,'curiosity').status,'matching_memories_found');
assert.equal(reflectOnMemory(state,'unknown subject').status,'no_matching_memories');
assert.equal(state.memory.length,3);
console.log('Memory recall tests passed');
