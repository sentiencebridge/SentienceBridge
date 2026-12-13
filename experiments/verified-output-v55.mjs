// Produce a read-only output bundle from actual decision engine outputs in the pinned CI process.
import {canonical,verify} from './decision-snapshot-v49.mjs';
import {canonicalHeadStore} from './decision-wire-v54.mjs';
import {createHash} from 'node:crypto';
export function verifiedOutputBundle(lines,expectedHeads){
 if(!Array.isArray(lines)||lines.length<1||lines.length>64||!Array.isArray(expectedHeads)||expectedHeads.length!==lines.length)return null;
 const store=canonicalHeadStore(64),out=[];
 try{
  for(let i=0;i<lines.length;i++){
   const s=JSON.parse(lines[i]),h=expectedHeads[i];
   if(!h||h.id!==s.body.id||h.revision!==s.body.revision||store.current(h.id)||!verify(s,h.digest)||!store.advance(canonical(s),h.digest,null))return null;
   out.push(s);
  }
  const body={schema:'cognitive.prototype.bundle.v55',authority:false,source:'pinned_experimental_engine',outputs:out};
  return {body,digest:createHash('sha256').update(canonical(body)).digest('hex')};
 }catch{return null;}
}
