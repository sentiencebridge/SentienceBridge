import {decide as base} from './decision-record-v46.mjs';
function dense(a){return Array.isArray(a)&&a.length===3&&[0,1,2].every(i=>Object.hasOwn(a,i));}
export function decide(reports,anchors,k){
 if(!dense(reports)||!dense(anchors))throw Error('incomplete evidence');
 return base(reports,anchors,k);
}
export function verifyRecord(reports,anchors,k,record){
 try{const expected=decide(reports,anchors,k);return record!==null&&typeof record==='object'&&!Array.isArray(record)&&Object.keys(record).length===Object.keys(expected).length&&Object.keys(expected).every(p=>Object.hasOwn(record,p)&&Object.is(record[p],expected[p]));}catch{return false;}
}
