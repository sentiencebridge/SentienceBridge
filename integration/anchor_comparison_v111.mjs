// V111: bounded neural language grounded in the verified snapshot's first two anchors.
// The deterministic validator only accepts/rejects the generated proposition.
export function withAnchorComparison(inner,ort,model,vocab,authorize){
 const denied={answer:null,authority:false};let closed=false;const idx=t=>vocab.indexOf(t);
 async function ask(s,retained,q){
  if(closed)return denied;const match=typeof q==='string'&&/^compare anchor (one|two) with anchor (one|two)[.!?]?$/i.exec(q.trim());
  if(!match)return inner.ask(s,retained,q);if(match[1].toLowerCase()===match[2].toLowerCase())return denied;
  try{if(!await authorize()||closed||s.digest!==retained||s.body.kind!=='decision'||s.body.data.record.authority!==false)throw Error();
   const a=s.body.data.anchors.slice(0,2);if(a.length!==2||a.some(x=>typeof x.available!=='boolean'||!Number.isInteger(x.value)||x.value<0||x.value>4))throw Error();
   const rev=match[1].toLowerCase()==='two',names=['alpha','beta'],order=rev?[1,0]:[0,1],v=order.map(i=>names[i]);const question=['compare',v[0],'with',v[1]].map(idx);while(question.length<8)question.push(idx('<pad>'));
   const m=a.map(x=>Number(x.available)),d=m.every(Boolean)?a[0].value-a[1].value:0,n=[Math.tanh(d/3),Math.tanh(Math.abs(d)/3),...m,0,0],prefix=Array(12).fill(idx('<pad>'));prefix[0]=idx('<bos>');let out=[],ended=false;
   for(let i=0;i<12;i++){const p=await model.run({question:new ort.Tensor('int64',BigInt64Array.from(question,BigInt),[1,8]),features:new ort.Tensor('float32',Float32Array.from(n),[1,6]),prefix:new ort.Tensor('int64',BigInt64Array.from(prefix,BigInt),[1,12])});const z=Array.from(p.logits.data.slice(i*vocab.length,(i+1)*vocab.length));if(z.length!==vocab.length||!z.every(Number.isFinite))throw Error();const k=z.indexOf(Math.max(...z));if(k===idx('<eos>')){ended=true;break;}out.push(vocab[k]);if(i<11)prefix[i+1]=k;}
   const missing=m.indexOf(0),rel=a[order[0]].value-a[order[1]].value;const expected=m.every(Boolean)?[v[0],'is',rel>0?'higher':rel<0?'lower':'equal',rel===0?'to':'than',v[1]]:m.every(x=>x===0)?['cannot','compare','because','both','are','missing']:['cannot','compare','because',names[missing],'is','missing'];
   if(!ended||out.join(' ')!==expected.join(' ')||!await authorize()||closed)throw Error();
   return {answer:out.map(x=>x==='alpha'?'anchor one':x==='beta'?'anchor two':x).join(' '),intent:6,digest:retained,authority:false};
  }catch{return denied;}
 }
 return {ask,clear:()=>inner.clear(),async close(){closed=true;await Promise.allSettled([inner.close(),model.release()]);}};
}
