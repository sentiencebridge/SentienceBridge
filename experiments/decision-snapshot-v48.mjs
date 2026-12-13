import {createHash} from 'node:crypto';import {decide,verifyRecord} from './decision-verifier-v47.mjs';
export function snapshot(id,revision,reports,anchors,k){
 if(typeof id!=='string'||!/^[a-z0-9-]{1,40}$/.test(id)||!Number.isSafeInteger(revision)||revision<1)throw Error('identity');
 const r=reports.slice(),a=anchors.map(x=>({available:x.available,value:x.value}));const record=decide(r,a,k);
 const body={id,revision,kind:'decision',data:{reports:r,anchors:a,record}};
 return {body,digest:createHash('sha256').update(JSON.stringify(body)).digest('hex')};
}
export function verifySnapshot(s,retained){
 try{return s.digest===retained&&createHash('sha256').update(JSON.stringify(s.body)).digest('hex')===retained&&verifyRecord(s.body.data.reports,s.body.data.anchors,s.body.data.record.required,s.body.data.record);}catch{return false;}
}
