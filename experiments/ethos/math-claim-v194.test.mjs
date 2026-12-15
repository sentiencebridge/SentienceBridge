import './math-claim-v193.test.mjs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
import {reviewSensitivity} from './math-claim-v194.mjs';
const root=resolve(process.env.HESTIA_SOURCE||'hestia-source','experiments/hestia');
const load=k=>import(pathToFileURL(resolve(root,k+'.mjs')));
const {createHestia}=await load('runtime'),{sensitivity}=await load('garden-compare-v47');
const {compareRequests}=await load('garden-compare-v33');
const json=k=>JSON.parse(readFileSync(resolve(root,k+'.json')));
const c=json('concepts'),w=json('world'),h=createHestia(c,w);
h.act({type:'move',target:'garden'});
const j=h.exportJournal(),counts=[8,13,21,34,55,89,144],pair=['golden','sqrt2'];
const r=sensitivity(c,w,j,counts,pair);
const records=counts.map(count=>compareRequests(c,w,j,{count,pattern:pair[0]},{count,pattern:pair[1]})).reverse();
test('accept bounded recomputed sensitivity without granting authority',()=>{
 const x=reviewSensitivity(r,records,counts,pair);
 assert.equal(x.count,7);assert.equal(x.authority,false);assert.equal(x.ingestion,false);
});
test('reject unverified trends, missing evidence, switched requests or persistence',()=>{
 for(const edit of [{authority:true},{ingestion:true},{stable:!r.stable},{positive:12},{medianDelta:0},{omissionMedians:[...r.omissionMedians.slice(1),null]}]){
  assert.equal(reviewSensitivity({...r,...edit},records,counts,pair),null);
 }
 assert.equal(reviewSensitivity(r,records,counts,pair.toReversed()),null);
 assert.equal(reviewSensitivity(r,records.slice(1),counts,pair),null);
});
