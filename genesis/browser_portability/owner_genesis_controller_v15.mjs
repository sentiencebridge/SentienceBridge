// Owner-only browser inference lifecycle; staged and injected dependencies.
// RLS remains the real download boundary. Never trust UI state as access control.
export function ownerGenesisController({client,ownerId,loader,assets,manifest,workerFactory,onClear=()=>{},onProgress=()=>{},authorizationTimeoutMs=10000}){
 if(!Number.isInteger(authorizationTimeoutMs)||authorizationTimeoutMs<1||authorizationTimeoutMs>30000)throw Error('Invalid authorization timeout');
 let epoch=0,worker=null,ready=false,pending=null,sequence=0,closed=false,starting=false,asking=false;
 const fail=e=>{if(pending){clearTimeout(pending.timer);pending.reject(e);pending=null;}};
 function invalidate(){epoch++;ready=false;starting=false;asking=false;const previous=worker;worker=null;try{loader.invalidate();}catch{}try{previous?.terminate();}catch{}fail(Error('Session ended'));try{onClear();}catch{}}
 async function authorize(){
  let timer;
  try{
   const result=await Promise.race([Promise.resolve().then(()=>client.auth.getUser()),new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error('Owner authorization timed out')),authorizationTimeoutMs);})]);
   const {data,error}=result;
   if(error||data?.user?.id!==ownerId||!data.user.email_confirmed_at)throw Error('Owner authorization required');
  }finally{clearTimeout(timer);}

 }
 function rpc(type,data,transfer=[]){
  if(!worker||pending)throw Error('Model unavailable or busy');
  const id=++sequence;
  return new Promise((resolve,reject)=>{
   const timer=setTimeout(()=>{invalidate();},120000);
   pending={id,resolve,reject,timer};
   try{worker.postMessage({type,id,...data},transfer);}catch(e){fail(e);}
  });
 }
 async function start(){
  if(closed||starting||ready||worker)throw Error('Already active or closed');
  starting=true;const generation=epoch;let model=null,tokenizer=null;
  try{
   await authorize();if(generation!==epoch)throw Error('Session ended');
   model=await loader.download('v1/genesis.onnx',assets.model);
   if(generation!==epoch)throw Error('Session ended');
   tokenizer=await loader.download('v1/tokenizer.json',assets.tokenizer);
   if(generation!==epoch)throw Error('Session ended');
   await authorize();if(generation!==epoch)throw Error('Session ended');
   worker=workerFactory();const ownWorker=worker;
   worker.onmessage=({data})=>{
    if(worker!==ownWorker||generation!==epoch)return;
    if(data?.type==='progress'){if(typeof data.stage==='string'&&data.stage.length<=128){try{onProgress(data.stage);}catch{}}return;}
    if(!pending||data?.id!==pending.id)return;
    const p=pending;pending=null;clearTimeout(p.timer);if(data.error)p.reject(Error('Model worker failed'));else p.resolve(data);
   };
   worker.onerror=worker.onmessageerror=()=>{if(worker===ownWorker&&generation===epoch)invalidate();};
   const reply=await rpc('init',{model:model.buffer,tokenizer:tokenizer.buffer,manifest},[model.buffer,tokenizer.buffer]);
   if(reply.ready!==true||generation!==epoch)throw Error('Model initialization failed');
   await authorize();if(generation!==epoch)throw Error('Session ended');
   ready=true;
  }catch(e){if(generation===epoch)invalidate();throw e;}
  finally{if(model?.byteLength)model.fill(0);if(tokenizer?.byteLength)tokenizer.fill(0);if(generation===epoch)starting=false;}
 }
 async function ask(context,question){
  const generation=epoch;
  if(closed||!ready)throw Error('Model unavailable');
  if(typeof context!=='string'||typeof question!=='string'||context.length>16000||question.length>2000||!question.trim())throw Error('Invalid generation request');
  if(asking)throw Error('Model busy');
  asking=true;
  try{
   await authorize();if(generation!==epoch)throw Error('Session ended');
   const r=await rpc('generate',{context,question});
   await authorize();if(generation!==epoch)throw Error('Session ended');
   if(typeof r.result?.answer!=='string'||r.result.answer.length>16000||!r.result.answer.trim()||r.result.verified!==false)throw Error('Invalid neural response');
   return {answer:r.result.answer,verified:false};
  }catch(e){if(generation===epoch&&!pending)invalidate();throw e;}
  finally{if(generation===epoch)asking=false;}
 }
 const {data:{subscription}}=client.auth.onAuthStateChange((event,session)=>{
  // Do not call an async Supabase auth method in this callback.
  if(event==='SIGNED_OUT'||!session||session.user?.id!==ownerId)invalidate();
 });
 async function revalidate(){
  const generation=epoch;if(closed||!ready)return false;
  try{await authorize();return generation===epoch&&ready&&!closed;}
  catch(e){if(generation===epoch)invalidate();return false;}
 }
 function close(){if(closed)return;closed=true;invalidate();try{subscription.unsubscribe();}catch{}}
 return {start,ask,invalidate,close,revalidate};
}
