import {test} from 'node:test';import assert from 'node:assert/strict';
// Check on-device language availability only. Never install packs or start recording automatically.
export async function localVoiceStatus(Recognition,lang){if(typeof lang!=='string'||! /^[a-z]{2,3}(-[A-Za-z0-9]{2,8}){0,3}$/.test(lang))return {ready:false,reason:'language'};if(typeof Recognition!=='function'||typeof Recognition.available!=='function'||!('processLocally' in Recognition.prototype))return {ready:false,reason:'unsupported'};try{const s=await Recognition.available({langs:[lang],processLocally:true});return {ready:s==='available',reason:s==='available'?'local_ready':s==='downloadable'?'pack_required':'unavailable'}}catch{return {ready:false,reason:'unavailable'}}}
class R{get processLocally(){return true}static async available(o){assert.equal(o.processLocally,true);return 'available'}}
test('local capability checked without creating recognizer',async()=>assert.deepEqual(await localVoiceStatus(R,'en-US'),{ready:true,reason:'local_ready'}));
test('missing pack not silently installed',async()=>{class P extends R{static async available(){return 'downloadable'}}assert.equal((await localVoiceStatus(P,'en-US')).reason,'pack_required')});
test('unsupported API fails closed',async()=>assert.equal((await localVoiceStatus(function(){},'en-US')).ready,false));
