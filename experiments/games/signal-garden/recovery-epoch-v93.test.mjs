import {test} from 'node:test';import assert from 'node:assert/strict';import {scopedRecovery} from './recovery-scope-v92.test.mjs';
export function epochRecovery(scope,epoch){if(typeof epoch!=='string'||!epoch||epoch.length>128)throw Error('epoch');const l=scopedRecovery(scope);return Object.freeze({recover(s,id,max,activeScope,activeEpoch){if(activeEpoch!==epoch)return null;return l.recover(s,id,max,activeScope)}})}
const s={version:1,id:'a',remainingMs:100,completed:false,paused:true};
test('old epoch cannot restore',()=>{const l=epochRecovery('p','new');assert.equal(l.recover(s,'a',100,'p','old'),null);assert(l.recover(s,'a',100,'p','new'))});
test('wrong profile still rejected',()=>assert.equal(epochRecovery('p','new').recover(s,'a',100,'q','new'),null));
test('empty epoch rejected',()=>assert.throws(()=>epochRecovery('p','')));
