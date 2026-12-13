import {test} from 'node:test';import assert from 'node:assert/strict';import {completeReview} from './recount-batch-complete-v122.test.mjs';
// Host clock checks a review session deadline; no adjustment authorization.
export function reviewWithinSession(entries,keys,expected,session,now){if(!session||typeof session.id!=='string'||!session.id||!Number.isFinite(now)||!Number.isFinite(session.opened)||!Number.isFinite(session.expires)||session.expires<=session.opened||session.expires-session.opened>86400||now<session.opened||now>=session.expires)return false;return completeReview(entries,keys,expected)}
test('expired session rejected',()=>assert(!reviewWithinSession([],new Map(),[],{id:'a',opened:0,expires:10},10)));
test('future session rejected',()=>assert(!reviewWithinSession([],new Map(),[],{id:'a',opened:20,expires:30},10)));
test('malformed interval rejected',()=>assert(!reviewWithinSession([],new Map(),[],{id:'a',opened:10,expires:0},5)));
