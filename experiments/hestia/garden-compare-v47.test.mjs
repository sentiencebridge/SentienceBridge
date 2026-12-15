import './garden-compare-v46b.test.mjs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHestia} from './runtime.mjs';
import {sensitivity} from './garden-compare-v47.mjs';
const read=k=>JSON.parse(readFileSync(new URL('./'+k+'.json',import.meta.url)));
const c=read('concepts'),w=read('world'),h=createHestia(c,w);
h.act({type:'move',target:'garden'});
const j=h.exportJournal(),counts=[8,13,21,34,55,89,144],pair=['golden','sqrt2'];
test('omission medians reverse with pair and preserve journal',()=>{
 const pin=JSON.stringify(j),a=sensitivity(c,w,j,counts,pair);
 const b=sensitivity(c,w,j,counts.toReversed(),pair.toReversed());
 assert.equal(a.stable,b.stable);
 assert.equal(a.omissionMedians.length,7);
 a.omissionMedians.forEach((v,i)=>assert.ok(v===-b.omissionMedians[i]));
 assert.ok(Object.isFrozen(a.omissionMedians));
 assert.equal(JSON.stringify(j),pin);assert.equal(a.authority,false);assert.equal(a.ingestion,false);
 console.log(JSON.stringify({protocol:'hestia-v47',stable:a.stable,median:a.medianDelta,n:counts.length}));
});
test('invalid or insufficient sample is never a trend',()=>{
 for(const bad of [[3,5],[3,5,5],[3,,8],[3,5,145]])assert.equal(sensitivity(c,w,j,bad,pair),null);
 assert.equal(sensitivity(c,w,j,counts,['golden','golden']),null);
});
