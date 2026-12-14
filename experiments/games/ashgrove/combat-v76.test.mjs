import {test} from 'node:test';import assert from 'node:assert/strict';import {moveCrypt,lineOfSight,walkable} from './crypt-v73.mjs';
test('large movement cannot tunnel through a wall',()=>{const p={x:-10,z:-9};assert(walkable(10,-9)===false);moveCrypt(p,-10,0);assert.equal(p.z,-9)});
test('open floor movement still works',()=>{const p={x:-10,z:-9};moveCrypt(p,-9,-9);assert.deepEqual(p,{x:-9,z:-9})});
test('out of map and nonfinite endpoints are rejected',()=>{const p={x:-10,z:-9};for(const x of [Infinity,NaN,1e100])assert(!lineOfSight(p,{x,z:-9}))});
