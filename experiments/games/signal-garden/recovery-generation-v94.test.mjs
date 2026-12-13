import {test} from 'node:test';import assert from 'node:assert/strict';import {epochRecovery} from './recovery-epoch-v93.test.mjs';
// Host-issued checkpoint generation is checked before consuming the recovery ID.
export function generationRecovery(scope,epoch,generation){if(!Number.isSafeInteger(generation)||generation<0)throw Error('generation');const l=epochRecovery(scope,epoch);return Object.freeze({recover(s,id,max,activeScope,activeEpoch,activeGeneration){if(activeGeneration!==generation)return null;return l.recover(s,id,max,activeScope,activeEpoch)}})}
const s={version:1,id:'a',remainingMs:100,completed:false,paused:true};
test('obsolete generation rejected',()=>{const l=generationRecovery('p','e',2);assert.equal(l.recover(s,'a',100,'p','e',1),null);assert(l.recover(s,'a',100,'p','e',2))});
test('epoch still checked',()=>assert.equal(generationRecovery('p','e',2).recover(s,'a',100,'p','old',2),null));
test('invalid generation rejected',()=>assert.throws(()=>generationRecovery('p','e',-1)));
