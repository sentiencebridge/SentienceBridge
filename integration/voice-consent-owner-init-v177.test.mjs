import {test} from 'node:test';import assert from 'node:assert/strict';import {managedVoice} from './voice-consent-unsubscribe-v176.test.mjs';
// Require a currently authorized owner before subscribing or creating capture gate.
export function ownerVoiceGate(opts,doc,win,subscribe,readOwner,clock,permission,subscribePermission){let owner;try{owner=readOwner()}catch{return null}if(owner?.authorized!==true||typeof owner.epoch!=='string'||!owner.epoch)return null;return managedVoice(opts,doc,win,subscribe,readOwner,clock,permission,subscribePermission)}
const setup=owner=>{let subs=0;class R{constructor(){this.processLocally=false}start(){}abort(){}}const doc=new EventTarget(),win=new EventTarget();doc.visibilityState='visible';const sub=()=>{subs++;return()=>{}};return {g:ownerVoiceGate({Recognition:R,lang:'en-US',ready:true,secure:true,visible:true},doc,win,sub,()=>owner,()=>0,()=>true,sub),subs:()=>subs}};
test('unauthorized owner creates no gate or subscriptions',()=>{const x=setup({authorized:false,epoch:'e'});assert.equal(x.g,null);assert.equal(x.subs(),0)});
test('missing epoch rejected',()=>assert.equal(setup({authorized:true}).g,null));
test('authorized session can explicitly grant and start',()=>{const x=setup({authorized:true,epoch:'e'});assert(x.g.grant());assert(x.g.start());x.g.dispose()});
