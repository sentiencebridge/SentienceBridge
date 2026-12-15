import {reviewExpectedCounts} from './math-claim-v180.mjs';

// A caller-supplied summary alone cannot establish sensitivity. Recompute every
// omitted median from verified claim pairs. Require the original requested order.
export function reviewSensitivity(result,records,counts,pair){
 if(result?.authority!==false||result.ingestion!==false||result.scope!=='synthetic-geometry'||
    ![result.claims,records,counts,result.omissionMedians].every(a=>Array.isArray(a)&&
     a.length>=3&&a.length<=8&&Array.from(a).every(x=>x!=null))||
    !Array.isArray(pair)||pair.length!==2||result.omissionMedians.length!==counts.length)return null;
 if(!reviewExpectedCounts(result.claims,records,counts))return null;
 const order=counts.slice().sort((a,b)=>a-b);
 if(!result.claims.every((c,i)=>c.count===order[i]&&c.patterns[0]===pair[0]&&c.patterns[1]===pair[1]))return null;
 const d=result.claims.map(c=>c.spacingDelta);
 function median(values){
  const x=values.slice().sort((a,b)=>a-b);
  return (x[Math.floor((x.length-1)/2)]+x[Math.floor(x.length/2)])/2;
 }
 const full=median(d),omissions=d.map((_,i)=>median(d.filter((_,k)=>k!==i)));
 const stable=full!==0&&omissions.every(n=>Math.sign(n)===Math.sign(full));
 if(result.stable!==stable||result.medianDelta!==full||result.minDelta!==Math.min(...d)||
    result.maxDelta!==Math.max(...d)||result.positive!==d.filter(x=>x>0).length||
    result.negative!==d.filter(x=>x<0).length||result.tied!==d.filter(x=>x===0).length||
    !omissions.every((v,i)=>v===result.omissionMedians[i]))return null;
 return Object.freeze({status:'reviewed',stable,count:d.length,authority:false,ingestion:false,
   requiresTrustedRecomputation:true});
}
