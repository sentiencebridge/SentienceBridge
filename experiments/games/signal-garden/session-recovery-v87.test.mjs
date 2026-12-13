import {test} from 'node:test';import assert from 'node:assert/strict';
export function checkpointChallenge(id,remainingMs,completed){if(typeof id!=='string'||!id||id.length>128||!(remainingMs===null||Number.isInteger(remainingMs)&&remainingMs>=0&&remainingMs<=600000)||typeof completed!=='boolean')throw Error('checkpoint');return Object.freeze({version:1,id,remainingMs,completed,paused:true})}
export function recoverChallenge(s){if(s?.version!==1||s.paused!==true)throw Error('version');return checkpointChallenge(s.id,s.remainingMs,s.completed)}
test('recovery always paused',()=>assert.deepEqual(recoverChallenge(checkpointChallenge('one',1200,false)),{version:1,id:'one',remainingMs:1200,completed:false,paused:true}));
test('negative time rejected',()=>assert.throws(()=>recoverChallenge({version:1,id:'a',remainingMs:-1,completed:false,paused:true})));
test('completed checkpoint preserved',()=>assert.equal(recoverChallenge(checkpointChallenge('a',0,true)).completed,true));
