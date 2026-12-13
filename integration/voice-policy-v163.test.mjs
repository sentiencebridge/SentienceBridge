import {test} from 'node:test';import assert from 'node:assert/strict';import {localVoiceStatus} from './voice-capability-v162.test.mjs';
// Only probe local availability if explicitly requested from a visible secure context.
export async function voicePolicy({requested,secure,visible,policy,Recognition,lang}){if(requested!==true||secure!==true||visible!==true)return {ready:false,reason:'context'};if(typeof policy?.allowsFeature==='function'&&!policy.allowsFeature('on-device-speech-recognition'))return {ready:false,reason:'policy'};return localVoiceStatus(Recognition,lang)}
class R{get processLocally(){return true}static async available(){return 'available'}}
const o={requested:true,secure:true,visible:true,Recognition:R,lang:'en-US'};
test('explicit local probe',async()=>assert.equal((await voicePolicy(o)).ready,true));
test('permission policy denial',async()=>assert.equal((await voicePolicy({...o,policy:{allowsFeature:()=>false}})).reason,'policy'));
test('hidden or unrequested probe rejected',async()=>{for(const x of [{visible:false},{requested:false},{secure:false}])assert.equal((await voicePolicy({...o,...x})).ready,false)});
