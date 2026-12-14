import {test} from 'node:test';import assert from 'node:assert/strict';import {restoreApproved,recordDigest} from './scenario-revision-digest-v133.test.mjs';
// Deduplicate identical approved records before updating the posterior.
export function restoreUnique(s,scope,prior,approved){if(!s||!Array.isArray(s.records)||s.records.length>64||s.records.some(r=>r?.scope!==scope))throw Error('snapshot');const accepted=new Map();for(const r of s.records){try{if(approved.get(r.id)===recordDigest(r)&&!accepted.has(r.id))accepted.set(r.id,r)}catch{}}return restoreApproved({...s,records:[...accepted.values()]},scope,prior,approved)}
const r={scope:'lab',id:'x',verified:true,likelihood:[.9,.1]},s={version:1,scope:'lab',prior:[.5,.5],records:[r]},a=new Map([['x',recordDigest(r)]]);
test('duplicate approved evidence does not multiply confidence',()=>assert.deepEqual(restoreUnique({...s,records:[r,r,r]},'lab',[.5,.5],a).result.posterior,restoreUnique(s,'lab',[.5,.5],a).result.posterior));
test('invalid duplicate cannot shadow approved original',()=>assert.deepEqual(restoreUnique({...s,records:[{...r,likelihood:[.1,.9]},r]},'lab',[.5,.5],a).result.posterior,restoreUnique(s,'lab',[.5,.5],a).result.posterior));
test('foreign scope rejected',()=>assert.throws(()=>restoreUnique({...s,records:[{...r,scope:'other'}]},'lab',[.5,.5],a)));
