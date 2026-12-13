import test from 'node:test';import assert from 'node:assert/strict';import {nextChallenge} from './adaptive-catalog-v73.mjs';
test('feedback selects actual solvable catalog entries',()=>{const a=nextChallenge(17,'medium','too_hard'),b=nextChallenge(17,'medium','too_easy');assert.equal(a.tier,'easy');assert.equal(b.tier,'hard');assert(a.moves<=b.moves);assert.equal(b.telemetry,false);});
