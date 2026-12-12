import {test} from 'node:test';import assert from 'node:assert/strict';import {strictJSON} from './strict-json-v53.mjs';
test('valid JSON matches native parser',()=>{const s='{"a":[true,false,null,-1.2e3,{"x":"a\\\"b"}],"b":{}}';assert.deepEqual(strictJSON(s),JSON.parse(s));});
test('duplicate decoded keys rejected',()=>{for(const s of ['{"a":1,"a":2}','{"a":1,"\\u0061":2}','{"x":[{"y":1,"y":2}]}'])assert.throws(()=>strictJSON(s));});
test('truncated and deep input rejected',()=>{for(const s of ['{"a":1,}','[1,]','[1','{}{}','['.repeat(66)+'0'+']'.repeat(66)])assert.throws(()=>strictJSON(s));});

test('nonfinite values fail closed',()=>{assert.throws(()=>strictJSON('{"x":1e999}'));assert.throws(()=>strictJSON('[-1e999]'));assert.deepEqual(strictJSON('[1e3,-0.5]'),[1000,-.5]);});

test('unsafe integer rejects lossy numeric identity',()=>{for(const v of ['9007199254740993','-9007199254740993','1e20'])assert.throws(()=>strictJSON(v));assert.equal(strictJSON('9007199254740991'),9007199254740991);});

test('numeric underflow rejected rather than silently zeroed',()=>{for(const s of ['1e-999','-1e-999','0.0001e-999'])assert.throws(()=>strictJSON(s));assert.equal(strictJSON('0e-999'),0);});

test('unpaired UTF16 surrogate escapes rejected',()=>{for(const v of ['"\\ud800"','"\\udc00"','{"\\ud800":1}'])assert.throws(()=>strictJSON(v));assert.equal(strictJSON('"\\ud83d\\ude00"'),'😀');});

test('overlong numeric tokens are rejected',()=>{assert.throws(()=>strictJSON('0.'+'0'.repeat(130)+'1'));assert.throws(()=>strictJSON('1e'+'0'.repeat(130)));assert.equal(strictJSON('0.125'),.125);});

test('bounded number of JSON values',()=>{assert.throws(()=>strictJSON('['+'0,'.repeat(50000)+'0]'));assert.equal(strictJSON('['+'0,'.repeat(1000)+'0]').length,1001);});

test('oversized object keys rejected without limiting ordinary values',()=>{assert.throws(()=>strictJSON(JSON.stringify({['x'.repeat(4097)]:1})));assert.equal(strictJSON(JSON.stringify({x:'y'.repeat(5000)})).x.length,5000);});
