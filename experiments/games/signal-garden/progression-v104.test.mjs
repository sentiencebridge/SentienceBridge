import {test} from 'node:test';import assert from 'node:assert/strict';import {nextRound} from './progression-v103.test.mjs';
export function roundController(input){let state={...input},completed=[],pending=null;return Object.freeze({choose(index,feedback){if(pending)throw Error('pending');const r=nextRound(state,completed,index,feedback);pending=r.selected;return r},finish(id){if(!pending||typeof id!=='string'||!id||id.length>128)return false;completed=[...new Set([...completed,id])].slice(-128);pending=null;state={...state,seed:(state.seed+7919)>>>0};return true},count:()=>completed.length})}
const input={seed:42,tier:'medium',feedback:[],adaptive:false};
test('explicit round completion required',()=>{const c=roundController(input);assert(!c.finish('a'));c.choose(0,'just_right');assert(c.finish('a'));assert.equal(c.count(),1)});
test('pending challenge cannot be replaced',()=>{const c=roundController(input);c.choose(0,'just_right');assert.throws(()=>c.choose(1,'too_easy'))});
test('repeat ID does not increase achievement',()=>{const c=roundController(input);for(let i=0;i<2;i++){c.choose(0,'just_right');assert(c.finish('a'))}assert.equal(c.count(),1)});
