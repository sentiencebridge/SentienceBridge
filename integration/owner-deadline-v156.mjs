import {versionedAthena} from './owner-version-v155.mjs';
// Fail closed on stalled inference. Abort signal is advisory; no memory writes are permitted.
export function deadlineAthena(config,limits={},ms=1500){
 if(typeof config?.infer!=='function'||!Number.isSafeInteger(ms)||ms<1||ms>30000)throw Error('deadline');
 return versionedAthena({...config,infer:async job=>{const ctl=new AbortController();let timer;try{return await Promise.race([Promise.resolve().then(()=>config.infer(job,ctl.signal)),new Promise(resolve=>{timer=setTimeout(()=>{ctl.abort();resolve(null);},ms);})]);}catch{return null;}finally{clearTimeout(timer);}}},limits);
}