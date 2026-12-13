import {test} from 'node:test';import assert from 'node:assert/strict';import {boundedRecoveryLedger} from './checkpoint-bounded-recovery-v91.test.mjs';
// Independent bounded ledgers per host-selected profile.
export function scopedRecovery(scope){if(typeof scope!=='string'||!scope||scope.length>128)throw Error('scope');const l=boundedRecoveryLedger();return Object.freeze({recover(snapshot,id,max,activeScope){if(activeScope!==scope)return null;return l.recover(snapshot,id,max)}})}
const s={version:1,id:'a',remainingMs:100,completed:false,paused:true};
test('different profile rejected without consuming checkpoint',()=>{const l=scopedRecovery('a');assert.equal(l.recover(s,'a',100,'b'),null);assert(l.recover(s,'a',100,'a'))});
test('profile ledgers independent',()=>{assert(scopedRecovery('a').recover(s,'a',100,'a'));assert(scopedRecovery('b').recover(s,'a',100,'b'))});
test('invalid profile rejected',()=>assert.throws(()=>scopedRecovery('')));
