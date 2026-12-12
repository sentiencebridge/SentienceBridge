import {test} from 'node:test';import assert from 'node:assert/strict';import {strictJSON} from './strict-json-v45.mjs';
test('valid JSON matches native parser',()=>{const s='{"a":[true,false,null,-1.2e3,{"x":"a\\\"b"}],"b":{}}';assert.deepEqual(strictJSON(s),JSON.parse(s));});
test('duplicate decoded keys rejected',()=>{for(const s of ['{"a":1,"a":2}','{"a":1,"\\u0061":2}','{"x":[{"y":1,"y":2}]}'])assert.throws(()=>strictJSON(s));});
test('truncated and deep input rejected',()=>{for(const s of ['{"a":1,}','[1,]','[1','{}{}','['.repeat(66)+'0'+']'.repeat(66)])assert.throws(()=>strictJSON(s));});
