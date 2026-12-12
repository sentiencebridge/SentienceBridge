// Original review queue, not an inventory adjustment tool.
// Prioritize conflicts and duplicates; matched records remain visible in the report.
export function queue(report){
 if(report?.status!=='review_only'||!Array.isArray(report.rows))return {status:'review',items:[]};
 const items=report.rows.filter(r=>r.first!=='matched'||r.second!=='matched'||!r.recount_agrees).map(r=>{
  const statuses=[r.first,r.second];
  const reason=statuses.includes('duplicate_review')?'duplicate':statuses.includes('not_counted')?'coverage':!r.recount_agrees?'recount_disagreement':'consistent_discrepancy';
  const priority={duplicate:0,recount_disagreement:1,coverage:2,consistent_discrepancy:3}[reason];
  return {product:r.product,serial:r.serial,reason,priority,adjustment_allowed:false};
 }).sort((a,b)=>a.priority-b.priority||a.product.localeCompare(b.product)||a.serial.localeCompare(b.serial));
 return {status:'review_only',items};
}
