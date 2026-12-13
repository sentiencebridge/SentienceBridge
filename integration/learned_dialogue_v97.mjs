// Learned semantic parser joined to bounded conversational memory, no action execution.
export function semanticTokens(q,vocab){
 if(typeof q!=='string'||q.length>200||!/^(?:please )?(?:repeat|recall|quote|explain|clarify|interpret) (?:the |your )?(?:(?:[a-z]+|[1-8]) most recent (?:answer|response)|(?:answer|response) number (?:[a-z]+|[1-8]) from the end)(?: again)?$/.test(q.toLowerCase().trim()))return null;
 const x=q.toLowerCase().trim().split(/\s+/).map(t=>vocab.indexOf(t)+1);
 return x.includes(0)||x.length>16?null:[...x,...Array(16-x.length).fill(0)];
}
export async function semanticParse(ort,session,q,vocab){
 const t=semanticTokens(q,vocab);if(!t)return null;
 const p=await session.run({tokens:new ort.Tensor('int64',BigInt64Array.from(t,BigInt),[1,16])});
 const select=(t,n)=>{const a=Array.from(t.data);if(a.length!==n||!a.every(Number.isFinite))return null;const k=a.indexOf(Math.max(...a));return 1/a.reduce((s,v)=>s+Math.exp(v-a[k]),0)>=.8?k:null;};
 const a=select(p.operation,2),i=select(p.address,8);return a===null||i===null?null:[a,i];
}
const canonical=x=>x===null||typeof x!=='object'?JSON.stringify(x):Array.isArray(x)?'['+x.map(canonical).join(',')+']':'{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}';
const hash=async x=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(canonical(x)))),b=>b.toString(16).padStart(2,'0')).join('');
export function learnedDialogue(inner,ort,session,vocab,authorize){
 let history=[],scope=null,closed=false,busy=false,epoch=0;
 const denied={answer:null,authority:false};
 function clear(){epoch++;history=[];scope=null;inner.clear();}
 async function close(){if(closed)return;closed=true;clear();await Promise.allSettled([inner.close(),session.release()]);}
 async function ask(snapshot,retained,q){
  if(closed||busy)return denied;busy=true;let v=epoch;
  try{
   if(!await authorize()||closed||epoch!==v)throw Error();
   const s=structuredClone(snapshot);if(!/^[a-f0-9]{64}$/.test(retained)||s.digest!==retained||await hash(s.body)!==retained||closed||epoch!==v)throw Error();
   if(scope!==retained){clear();v=epoch;scope=retained;}
   let out;
   if(semanticTokens(q,vocab)){
    const p=await semanticParse(ort,session,q,vocab);if(!p||p[1]>=history.length)throw Error();
    const [a,i]=p,prior=history[i];
    if(a===0){out=prior;inner.clear();}
    else {if(s.body.kind!=='decision'||![0,3,5].includes(prior.intent))throw Error();out=await inner.ask(s,retained,'what is the assessment');}
   }else{out=await inner.ask(s,retained,q);}
   if(!out?.answer||out.digest!==retained||out.authority!==false||!await authorize()||closed||epoch!==v)throw Error();
   history=[Object.freeze({...out}),...history].slice(0,8);return {...out};
  }catch{if(v===epoch)clear();return denied;}finally{busy=false;}
 }
 return {ask,clear,close};
}
