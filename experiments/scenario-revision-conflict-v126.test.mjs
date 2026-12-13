import {test} from 'node:test';import assert from 'node:assert/strict';import {reviseBeliefs} from './scenario-audit-revision-v125.test.mjs';
// Equally verified contradictory records must not silently overwrite each other.
export function conflictAwareRevision(prior,records){if(!Array.isArray(records)||records.length>64)throw Error('bounds');const verified=new Map();for(const r of records){if(r?.verified===true){const k=JSON.stringify(r.likelihood);if(verified.has(r.id)&&verified.get(r.id)!==k)return {status:'conflict',posterior:null,authority:false};verified.set(r.id,k)}}return {status:'revised',...reviseBeliefs(prior,records)}}
test('verified contradiction abstains',()=>assert.equal(conflictAwareRevision([.5,.5],[{id:'a',verified:true,likelihood:[.9,.1]},{id:'a',verified:true,likelihood:[.1,.9]}]).status,'conflict'));
test('identical verified evidence counted once',()=>assert.equal(conflictAwareRevision([.5,.5],Array(2).fill({id:'a',verified:true,likelihood:[.9,.1]})).records,1));
test('verified revision supersedes noisy record',()=>assert(conflictAwareRevision([.5,.5],[{id:'a',verified:false,likelihood:[.9,.1]},{id:'a',verified:true,likelihood:[.1,.9]}]).posterior[1]>.89));
