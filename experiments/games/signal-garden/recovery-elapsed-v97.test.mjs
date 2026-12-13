import {test} from 'node:test';import assert from 'node:assert/strict';import {boundedIssue} from './recovery-issued-bound-v96.test.mjs';
// Recovery subtracts elapsed host time; clock rollback does not restore time.
export function timedIssue(scope,epoch,generation,clock){const l=boundedIssue(scope,epoch,generation),starts=new Map();return Object.freeze({issue(s,limit){const now=clock();if(!Number.isFinite(now)||!l.issue(s,limit))return false;starts.set(s.id,now);return true},recover(id){const now=clock(),then=starts.get(id);if(!Number.isFinite(now)||then===undefined||now<then)return null;const r=l.recover(id);if(!r)return null;starts.delete(id);return {...r,remainingMs:Math.max(0,r.remainingMs-(now-then))}}})}
const s={version:1,id:'a',remainingMs:100,completed:false,paused:true};
test('elapsed host time deducted',()=>{let now=0;const l=timedIssue('p','e',1,()=>now);assert(l.issue(s,100));now=30;assert.equal(l.recover('a').remainingMs,70)});
test('rollback rejected without consuming ID',()=>{let now=10;const l=timedIssue('p','e',1,()=>now);l.issue(s,100);now=9;assert.equal(l.recover('a'),null);now=20;assert.equal(l.recover('a').remainingMs,90)});
test('elapsed time cannot go negative',()=>{let now=0;const l=timedIssue('p','e',1,()=>now);l.issue(s,100);now=200;assert.equal(l.recover('a').remainingMs,0)});
