import {test} from 'node:test';import assert from 'node:assert/strict';import {suggestedBand,suggestedChallenge} from './adaptive-challenge-v30.mjs';import {bands} from './challenge-v3.mjs';import {solve} from './solver-v2.mjs';
test('bounded player-controlled suggestions reflect completed performance',()=>{
 const easy=[{moves:20,optimal:20,hints:0,undos:0},{moves:22,optimal:20,hints:0,undos:0}],hard=[{moves:40,optimal:20,hints:3,undos:1},{moves:42,optimal:20,hints:3,undos:1}];
 assert.equal(suggestedBand(easy),'expert');assert.equal(suggestedBand(hard),'relaxed');assert.equal(suggestedBand([]),'standard');assert.equal(suggestedBand([{moves:1},{}]),'standard');
 for(const h of [easy,hard,[]]){const a=suggestedChallenge(17,h),b=suggestedChallenge(17,h);assert.ok(a);assert.equal(a.game.seed,b.game.seed);const [lo,hi]=bands[a.band];assert.ok(a.moves>=lo&&a.moves<=hi);assert.equal(solve(a.game).length,a.moves);}
});