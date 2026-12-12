import test from 'node:test';
import assert from 'node:assert/strict';
import {pairedRoots,bootstrap} from './reciprocal-verification-paired.mjs';
test('preserve root clusters across cues and costs',()=>{const rows=[0,1].flatMap(root=>[0,1].flatMap(cue=>[.15,.35].flatMap(cost=>['base','check'].map(arm=>({root,episode:cue,cost,checkCost:.01,arm,utility:arm==='check'?root:0})))));assert.deepEqual(pairedRoots(rows,'base','check',.01),[0,1]);assert.throws(()=>pairedRoots(rows.slice(1),'base','check',.01));});
test('constant effect has exact interval',()=>{assert.deepEqual(bootstrap([.25,.25,.25],1,100).descriptive95,[.25,.25]);});
