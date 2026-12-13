import {test} from 'node:test';import assert from 'node:assert/strict';
import {canonical} from './decision-snapshot-v49.mjs';import {snapshot} from './decision-snapshot-v51.mjs';import {canonicalHeadStore} from './decision-wire-v54.mjs';
test('canonical transport, independent head, tampering and duplicate keys',()=>{
 const a=Array.from({length:3},()=>({available:true,value:1})),x=snapshot('case-a',1,[1,1,1],a,2),y=snapshot('case-a',2,[1,1,2],a,2),fork=snapshot('case-a',2,[1,2,2],a,2),h=canonicalHeadStore(1);
 const wire=canonical(x);assert.equal(h.advance(x,x.digest,null),false);
 assert.equal(h.advance(' '+wire,x.digest,null),false);assert.equal(h.advance(wire.replace('{"body":','{"digest":"'+x.digest+'","body":'),x.digest,null),false);
 assert.equal(h.advance(wire,y.digest,null),false);assert.equal(h.advance(wire,x.digest,null),true);
 assert.equal(h.advance(canonical(y),y.digest,x.digest),true);
 assert.equal(h.advance(canonical(fork),fork.digest,y.digest),false);
 const head=h.current('case-a');head.digest='modified';assert.equal(h.current('case-a').digest,y.digest);
});