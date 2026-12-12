import {test} from 'node:test';import assert from 'node:assert/strict';import {strictText} from './strict-text-v41.mjs';
test('exact valid UTF8 text retained',async()=>assert.equal(await strictText(new Blob(['a\r\n001'])), 'a\r\n001'));
test('malformed UTF8 and BOM fail closed',async()=>{for(const x of [[255],[239,187,191,65],[192,128]])await assert.rejects(strictText(new Blob([new Uint8Array(x)])));});
