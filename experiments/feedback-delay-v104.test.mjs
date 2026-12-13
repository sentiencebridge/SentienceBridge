import test from 'node:test';import assert from 'node:assert/strict';import {compare} from './feedback-delay-v104.mjs';
test('delayed feedback sensitivity across three seeds and delays',()=>{for(const seed of [10401,10402,10403])for(const delay of [8,64,256]){const s=compare(seed,delay,128);assert(s.shift.adaptive<s.shift.fixed);console.log(JSON.stringify({seed,delay,s,authority:false}));}});
