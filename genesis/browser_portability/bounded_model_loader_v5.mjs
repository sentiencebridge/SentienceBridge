// Staged adapter: bound whole asset downloads, including auth and integrity checks.
// Underlying loader owns its abort signal and checks the session generation.
import {privateModelLoader} from './private_model_loader_v3.mjs';
export function boundedModelLoader(options,{timeoutMs=60000}={}){
 if(!Number.isInteger(timeoutMs)||timeoutMs<1||timeoutMs>120000)throw Error('Invalid download deadline');
 const base=privateModelLoader(options);
 let active=null;
 function invalidate(){const run=active;active=null;base.invalidate();run?.stop(Error('Session ended'));}
 async function download(path,meta){
  if(active)throw Error('Download busy');
  let timer,stop;
  const cancelled=new Promise((_,reject)=>{stop=reject});
  const run={stop};active=run;
  const work=Promise.resolve().then(()=>{if(active!==run)throw Error('Session ended');return base.download(path,meta);}).then(bytes=>{
   if(active!==run){bytes.fill(0);throw Error('Session ended');}
   return bytes;
  });
  try{
   timer=setTimeout(()=>{if(active===run){active=null;base.invalidate();stop(Error('Model download timed out'));}},timeoutMs);
   return await Promise.race([work,cancelled]);
  }finally{clearTimeout(timer);if(active===run)active=null;}
 }
 return {download,invalidate};
}
