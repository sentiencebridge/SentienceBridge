import test from 'node:test';
import assert from 'node:assert/strict';
import {calibrateGroups} from './group-calibration-v67.mjs';
test('repeated successful probes cannot inflate independent evidence',()=>{
 const probes=Array.from({length:300},()=>({group:'same',correct:true}));
 assert.deepEqual(calibrateGroups(probes,[()=>true]),{selected:null,groups:1,authority:false,unit:'provenance_group'});
});
test('sufficient distinct successful groups support selection',()=>{
 const probes=Array.from({length:120},(_,i)=>({group:'g'+i,correct:true}));
 assert.equal(calibrateGroups(probes,[()=>true]).selected,0);
});
test('a failing accepted probe makes its entire group fail',()=>{
 const probes=Array.from({length:120},(_,i)=>({group:'g'+i,correct:true}));
 for(let i=0;i<20;i++)probes.push({group:'g'+i,correct:false});
 assert.equal(calibrateGroups(probes,[()=>true]).selected,null);
});
test('malformed provenance rejected',()=>{assert.throws(()=>calibrateGroups([{correct:true}],[()=>true]));});
