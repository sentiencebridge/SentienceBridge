import {test} from 'node:test';import assert from 'node:assert/strict';import {pursueCrypt,walkable} from './crypt-v73.mjs';
test('nonadjacent stale waypoint is replaced by local path step',()=>{const e={x:-11,z:-9,routeTargetKey:'-9,-9',routeWaypoint:{x:-9,z:-9}};assert(pursueCrypt(e,{x:-9,z:-9},.01,3));assert.deepEqual(e.routeWaypoint,{x:-10,z:-9});assert(walkable(e.x,e.z))});
