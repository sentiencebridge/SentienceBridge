// Review-only wrapper around V15, strict count coverage diagnostics.
import {parse,report} from './inventory-engine-v15.mjs';
import assert from 'node:assert/strict';
import {test} from 'node:test';
export function coverageReport(expected,first,second,meta){
 const result=report(expected,first,second,meta);
 if(result.status!=='review_only')return result;
 const violations=[];
 for(const [name,src] of [['first',first],['second',second]]){
  const covered=new Set(meta[name].covered);
  for(const [product,serial,location] of parse(src))if(!covered.has(location))violations.push({count:name,product,serial,location});
 }
 return violations.length?{status:'review_coverage_conflict',rows:[],violations,adjustment_allowed:false}:result;
}
const h='product,serial,location\n',e=h+'P1,001,A\n',a=e;
const meta={first:{snapshot:'S',session:'1',counter:'A',covered:['A']},second:{snapshot:'S',session:'2',counter:'B',covered:['A']}};
test('covered count retains baseline',()=>assert.deepEqual(coverageReport(e,a,a,meta),report(e,a,a,meta)));
test('undeclared observed location withholds report',()=>{const r=coverageReport(e,h+'P1,001,B\n',a,meta);assert.equal(r.status,'review_coverage_conflict');assert.equal(r.rows.length,0);assert.deepEqual(r.violations,[{count:'first',product:'P1',serial:'001',location:'B'}]);assert.equal(r.adjustment_allowed,false);});
test('second count coverage enforced',()=>assert.equal(coverageReport(e,a,h+'P1,002,C\n',meta).violations[0].count,'second'));
test('same counter still withheld',()=>assert.equal(coverageReport(e,a,a,{...meta,second:{...meta.second,counter:'A'}}).status,'review_independence'));
test('leading zeros retained and no mutation',()=>{let before=JSON.stringify(meta);assert.equal(coverageReport(e,a,a,meta).rows[0].serial,'001');assert.equal(JSON.stringify(meta),before);});
