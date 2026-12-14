import {test} from 'node:test';import assert from 'node:assert/strict';import {verifiedRound} from './progression-v105.test.mjs';import {solve} from './solver-v2.mjs';
export function gameControls(input){const c=verifiedRound(input);let current=null;return Object.freeze({choose(index,feedback){current=c.choose(index,feedback);return structuredClone(current)},play(action){const g=c.play(action);if(g)current={...current,game:g};return g},snapshot(){return current?{...structuredClone(current),completed:c.count()}:null}})}
const input={seed:42,tier:'medium',feedback:[],adaptive:false};
test('playable state is exposed only as a copy',()=>{const c=gameControls(input),r=c.choose(0,'just_right');r.game.won=true;assert(!c.snapshot().game.won)});
test('verified completion shown to player',()=>{const c=gameControls(input),r=c.choose(0,'just_right');for(const a of solve(r.game))c.play(a);assert(c.snapshot().game.won);assert.equal(c.snapshot().completed,1)});
