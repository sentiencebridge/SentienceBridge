import {test} from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';import {restoreAnchored} from './scenario-revision-anchor-v132.test.mjs';
export function recordDigest(r){return createHash('sha256').update(JSON.stringify([r.scope,r.id,r.likelihood])).digest('hex')}
export function restoreApproved(s,scope,prior,approved){if(!(approved instanceof Map))throw Error('approvals');return restoreAnchored(s,scope,prior,r=>approved.get(r.id)===recordDigest(r))}
const r={scope:'lab',id:'a',verified:true,likelihood:[.9,.1]},s={version:1,scope:'lab',prior:[.01,.99],records:[r]},a=new Map([['a',recordDigest(r)]]);
test('host approved exact record influences posterior',()=>assert(restoreApproved(s,'lab',[.5,.5],a).result.posterior[0]>.89));
test('changed likelihood fails approval',()=>assert.deepEqual(restoreApproved({...s,records:[{...r,likelihood:[.1,.9]}]},'lab',[.5,.5],a).result.posterior,[.5,.5]));
test('no approval means no evidence',()=>assert.deepEqual(restoreApproved(s,'lab',[.5,.5],new Map()).result.posterior,[.5,.5]));
