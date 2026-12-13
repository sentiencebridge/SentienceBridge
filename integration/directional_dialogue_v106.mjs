import {tokens,parseDirection,address} from './directional_parser_v101.mjs';
const canonical=x=>x===null||typeof x!=='object'?JSON.stringify(x):Array.isArray(x)?'['+x.map(canonical).join(',')+']':'{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}';
const hash=async x=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(canonical(x)))),b=>b.toString(16).padStart(2,'0')).join('');
export function directionalDialogue(inner,ort,session,vocab,authorize){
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
   if(typeof q==='string'&&/^repeat that[.!?]?$/i.test(q.trim())){if(!history.length)throw Error();out=history[0];inner.clear();}
   else if(tokens(q,vocab)){
    const p=address(await parseDirection(ort,session,q,vocab),history.length);if(!p)throw Error();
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
