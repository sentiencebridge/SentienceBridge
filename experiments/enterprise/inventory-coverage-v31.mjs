// Review-only wrapper around V15, strict count coverage diagnostics.
import {parse,report} from './inventory-engine-v15.mjs';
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
