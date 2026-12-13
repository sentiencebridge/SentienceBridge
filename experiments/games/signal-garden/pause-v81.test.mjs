import {test} from 'node:test';import assert from 'node:assert/strict';import {accessibleSession} from './session-access-v80.test.mjs';
export function pausable(saved,settings={},paused=false){if(typeof paused!=='boolean')throw Error('paused');const s=accessibleSession(saved,settings);return Object.freeze({next:()=>paused?null:s.next(),finish:(...a)=>!paused&&s.finish(...a),pause(v){if(typeof v!=='boolean')throw Error('pause');paused=v;},save:()=>({...s.save(),paused})});}
const s={version:78,seed:17,tier:'medium',adaptive:true,completed:[],feedback:[]};
test('pause preserves current challenge',()=>{const x=pausable(s),a=x.next();x.pause(true);assert.equal(x.next(),null);assert.equal(x.finish(a.seed,'just_right'),false);x.pause(false);assert.equal(x.next().seed,a.seed)});
test('pause state restored',()=>{const x=pausable(s,{},true).save();assert.equal(pausable(x.session,x.settings,x.paused).next(),null)});
test('invalid pause rejected',()=>assert.throws(()=>pausable(s,{},1)));
