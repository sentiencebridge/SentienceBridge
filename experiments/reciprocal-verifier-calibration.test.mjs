import test from 'node:test';
import assert from 'node:assert/strict';
import {betaAccuracy} from './reciprocal-verifier-calibration.mjs';
test('beta posterior retains uncertainty with all successes or failures',()=>{assert.equal(betaAccuracy([]).mean,.5);assert.equal(betaAccuracy([true,true,true]).mean,5/7);assert.equal(betaAccuracy([false,false,false]).mean,2/7);});
test('matching observations update without using evaluation labels',()=>{const p=betaAccuracy([true,false,true,false]);assert.equal(p.correct,2);assert.equal(p.mean,.5);assert.throws(()=>betaAccuracy([1]));});
