// Experimental eight-slot extension. Explicit ordinal grammar, neural index inference, scoped in-memory answers.
const ORD=[['first','one','1'],['second','two','2'],['third','three','3'],['fourth','four','4'],['fifth','five','5'],['sixth','six','6'],['seventh','seven','7'],['eighth','eight','8']];
export function addressFeatures(q){
 if(typeof q!=='string'||q.length>200)return null;
 q=q.toLowerCase().trim();
 if(!/^(?:repeat|say) (?:the |your )?(?:(?:[a-z]+|[1-8]) most recent (?:answer|response)|(?:answer|response) number (?:[a-z]+|[1-8]) from the end)(?: again| please| once more)?[.!?]?$/.test(q))return null;
 const w=q.match(/[a-z]+|[0-9]+/g)||[],m=ORD.map((g,i)=>g.some(x=>w.includes(x))?i:-1).filter(i=>i>=0);
 if(m.length!==1)return null;
 return [...ORD.map((_,i)=>4*Number(m.includes(i))),...['repeat','say','answer','response','number','recent','again','please','once','more'].map(x=>Number(w.includes(x)))];
}
export async function neuralAddress(ort,session,q){
 const f=addressFeatures(q);if(!f)return null;
 const out=await session.run({features:new ort.Tensor('float32',Float32Array.from(f),[1,18])});
 const a=Array.from(out.logits.data);if(a.length!==8||!a.every(Number.isFinite))return null;
 const k=a.indexOf(Math.max(...a)),p=1/a.reduce((n,v)=>n+Math.exp(v-a[k]),0);
 return p>=.8?k:null;
}
export function extendedDialogue(inner,ort,session,authorize){
 let history=[],scope=null,epoch=0,busy=false,closed=false;
 const denied={answer:null,authority:false};
 function clear(){epoch++;history=[];scope=null;inner.clear();}
 async function close(){if(closed)return;closed=true;clear();await Promise.allSettled([inner.close(),session.release()]);}
 function canonical(x){return x===null||typeof x!=='object'?JSON.stringify(x):Array.isArray(x)?'['+x.map(canonical).join(',')+']':'{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}';}
 async function hash(x){return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(canonical(x)))),x=>x.toString(16).padStart(2,'0')).join('');}
 async function ask(snapshot,retained,q){
  if(closed||busy)return denied;busy=true;let v=epoch;
  try{
   if(!await authorize()||closed||epoch!==v)throw Error();
   const s=structuredClone(snapshot);
   if(typeof retained!=='string'||! /^[a-f0-9]{64}$/.test(retained)||s.digest!==retained||await hash(s.body)!==retained)throw Error();
   if(closed||epoch!==v)throw Error();
   if(scope!==retained){clear();v=epoch;scope=retained;}
   let out;
   if(addressFeatures(q)){
    const i=await neuralAddress(ort,session,q);
    if(i===null||i>=history.length)throw Error();
    out=history[i];
    // Inner legacy router has not observed the replay; clear its short history rather than answer from stale context.
    inner.clear();
   }else{
    out=await inner.ask(s,retained,q);
    if(!out?.answer||out.digest!==retained||out.authority!==false)throw Error();
   }
   if(!await authorize()||closed||v!==epoch)throw Error();
   history=[Object.freeze({...out}),...history].slice(0,8);
   return {...out};
  }catch{if(v===epoch)clear();return denied;}finally{busy=false;}
 }
 return {ask,clear,close};
}
