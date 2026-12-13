import {test} from 'node:test';import assert from 'node:assert/strict';import {fresh} from './engine-v41.mjs';import {miraAdvice} from './mira-advice-v58.mjs';import {chooseConversation} from './relationship-v57.mjs';
const near=()=>{const s=fresh();s.player.x=s.npc.x;s.player.z=s.npc.z;return s};
test('wounded player receives relevant advice without changing state',()=>{const s=near();s.player.hp=20;s.player.herbs=0;const before=JSON.stringify(s);assert.equal(miraAdvice(s).kind,'recover');assert.equal(JSON.stringify(s),before)});
test('healthy explorer receives trust-aware advice',()=>{const s=near();s.discoveries.push('test');chooseConversation(s,'listen');chooseConversation(s,'scout');assert.equal(miraAdvice(s).kind,'ally');assert.equal(miraAdvice(near()).kind,'explore')});
test('arena cannot read npc guidance',()=>{const s=near();s.arena={};assert.equal(miraAdvice(s),null)});
