import {test} from 'node:test';import assert from 'node:assert/strict';import {restore,serialize} from './save-v27.mjs';
test('save import preserves legacy valid data and rejects duplicate decoded keys',()=>{
 const raw=serialize(17,[],true,'both');assert.equal(restore(raw).state.game.seed,17);
 assert.equal(restore(JSON.stringify(JSON.parse(raw),null,2)).state.game.seed,17);
 assert.throws(()=>restore(raw.replace('{"version":','{"seed":42,"version":')));
 assert.throws(()=>restore(raw.replace('{"version":','{"\\u0073eed":42,"version":')));
 assert.throws(()=>restore(raw.replace('"seed":17','"seed":1e-999')));
});