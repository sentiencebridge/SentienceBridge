// Candidate local preview turn guard. Server-side storage policy remains the authority.
export function createTurnGuard({check,timeout=4000}){
 if(typeof check!=='function'||!Number.isSafeInteger(timeout)||timeout<1||timeout>10000)throw Error('invalid guard');
 let generation=0,closed=false,active=false;
 async function live(){let timer;const controller=new AbortController();try{return await Promise.race([Promise.resolve().then(()=>check(controller.signal)).then(v=>v===true,()=>false),new Promise(r=>{timer=setTimeout(()=>{controller.abort();r(false);},timeout);})]);}finally{clearTimeout(timer);}}
 return Object.freeze({
  async run(infer){if(closed||active||typeof infer!=='function')return null;active=true;const g=generation;try{if(!await live()||closed||g!==generation){closed=true;return null;}const result=await infer();if(closed||g!==generation||!await live()||closed||g!==generation){closed=true;return null;}return result;}catch{closed=true;return null;}finally{active=false;}},
  close(){closed=true;generation++;},
  get closed(){return closed;}
 });
}
