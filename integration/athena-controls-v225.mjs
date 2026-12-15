import {privateSession} from './athena-private-session-v198.mjs';
// Owner identity comes from the existing authenticated client. No embedded keys,
// network speech fallback or automatic playback.
export async function mountAthena({client,ownerId,document,window,Recognition,speechSynthesis,Utterance}){
 const el=id=>document.getElementById(id),status=el('status'),draft=el('draft'),answer=el('answer'),listen=el('listen'),send=el('send'),speak=el('speak');
 if(!status||!draft||!answer||!listen||!send||!speak)throw Error('missing controls');
 let owner=false,closed=false,session,sub,sending=false;const capabilities=el('capabilities');const callbacks=new Set();
 const disable=()=>{listen.disabled=send.disabled=speak.disabled=true;draft.disabled=true};
 const revoke=()=>{if(closed)return;closed=true;owner=false;disable();
 const probe=el('probe-device'),info=el('device-result');
 if(probe)probe.disabled=true;
 if(info)info.textContent='';
 if(capabilities)capabilities.textContent='';
 draft.value='';answer.textContent='';status.textContent='Session closed';for(const f of [...callbacks])f();callbacks.clear();sub?.unsubscribe();session?.dispose()};
 disable();if(typeof client?.auth?.onAuthStateChange!=='function')throw Error('auth subscription required');
 window.addEventListener('pagehide',revoke,{once:true});
 const result=client.auth.onAuthStateChange((event,s)=>{if(event==='SIGNED_OUT'||(s?.user?.id!==ownerId)){revoke()}});sub=result?.data?.subscription;if(!sub||typeof sub.unsubscribe!=='function')throw Error('auth subscription');
 if(closed){sub.unsubscribe();return null}
 let data,error;try{({data,error}=await client.auth.getUser())}catch{revoke();return null}if(closed||error||data?.user?.id!==ownerId||(typeof data.user.email_confirmed_at!=='string'||!data.user.email_confirmed_at.trim())){revoke();return null}owner=true;
 const voice={cancel(){speechSynthesis?.cancel()},speak(text){const local=speechSynthesis?.getVoices?.().find(v=>v.localService===true&&v.lang.toLowerCase().startsWith('en'));if(!local||typeof Utterance!=='function')return false;const u=new Utterance(text);u.voice=local;speechSynthesis.speak(u);return true}};
 try{session=privateSession({client,ownerId,document,window,Recognition,voice,isAuthorized:()=>owner&&!closed,subscribeRevocation:f=>{callbacks.add(f);return()=>callbacks.delete(f)},review:t=>{draft.value=t;status.textContent='Review transcript, then send'},show:(v,state)=>{answer.textContent=v??'';status.textContent=state;speak.disabled=state!=='ready'}})}catch{revoke();return null}
 if(capabilities)capabilities.textContent=typeof Recognition==='function'?'Local speech capability can be checked by pressing Listen.':'On-device speech unavailable; typed mode.';
 listen.disabled=typeof Recognition!=='function';send.disabled=draft.disabled=false;status.textContent='Ready — typed text or on-device speech';speak.disabled=true;
 listen.onclick=async()=>{if(!owner||closed)return;const ok=await session.listen();if(!ok&&!closed)status.textContent='Local speech unavailable; type instead'};
 send.onclick=async()=>{if(!owner||closed||sending)return;sending=true;send.disabled=true;listen.disabled=true;const text=draft.value;try{if(await session.submitTyped(text)&&draft.value===text)draft.value=''}finally{sending=false;if(!closed){send.disabled=false;listen.disabled=typeof Recognition!=='function'}}};
 speak.onclick=()=>{if(owner&&!closed&&!session.speak())status.textContent='Local playback unavailable'};
 
 return Object.freeze({dispose:revoke,active:()=>owner&&!closed});
}
