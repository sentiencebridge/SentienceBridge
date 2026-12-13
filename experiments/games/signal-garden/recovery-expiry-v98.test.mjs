import {test} from 'node:test';import assert from 'node:assert/strict';import {timedIssue} from './recovery-elapsed-v97.test.mjs';
export function liveRecovery(scope,epoch,generation,clock){const l=timedIssue(scope,epoch,generation,clock);return Object.freeze({issue:(s,max)=>l.issue(s,max),recover(id){const r=l.recover(id);return r?{...r,completed:r.completed||r.remainingMs===0,paused:r.remainingMs>0&&r.paused}:null}})}
const s={version:1,id:'a',remainingMs:100,completed:false,paused:true};
test('expired checkpoint is completed not playable',()=>{let now=0;const l=liveRecovery('p','e',1,()=>now);l.issue(s,100);now=100;const r=l.recover('a');assert.equal(r.remainingMs,0);assert(r.completed);assert(!r.paused)});
test('live checkpoint remains paused',()=>{let now=0;const l=liveRecovery('p','e',1,()=>now);l.issue(s,100);now=10;assert(l.recover('a').paused)});
test('unknown checkpoint rejected',()=>assert.equal(liveRecovery('p','e',1,()=>0).recover('x'),null));
