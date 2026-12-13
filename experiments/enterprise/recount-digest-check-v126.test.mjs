import {test} from 'node:test';import assert from 'node:assert/strict';import {sessionDigest} from './recount-session-binding-v125.test.mjs';import {timingSafeEqual} from 'node:crypto';
export function matchesReviewDigest(id,entries,expected){try{if(typeof expected!=='string'||!/^[0-9a-f]{64}$/.test(expected))return false;return timingSafeEqual(Buffer.from(sessionDigest(id,entries),'hex'),Buffer.from(expected,'hex'))}catch{return false}}
const e=[{scope:'A',sha256:'a'.repeat(64)}],d=sessionDigest('s',e);
test('matching digest accepted',()=>assert(matchesReviewDigest('s',e,d)));
test('changed manifest rejected',()=>assert(!matchesReviewDigest('s',[{scope:'A',sha256:'b'.repeat(64)}],d)));
test('changed session rejected',()=>assert(!matchesReviewDigest('other',e,d)));
