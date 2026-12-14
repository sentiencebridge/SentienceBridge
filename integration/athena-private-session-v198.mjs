import {ownerChatTransport} from './owner-transport-v168.mjs';
import {mountOwnerVoice} from './owner-voice-v163.mjs';
import {localSpeech} from './local-speech-v164.mjs';
// Experimental composition: actual transport adapter, reviewed voice or typed text,
// explicit playback. Caller supplies verified auth and real user gestures.
export function privateSession({client,ownerId,document,window,Recognition,voice,isAuthorized,subscribeRevocation,review,show}){
 const transport=ownerChatTransport(client,ownerId);let dead=false,draft=null,output,input,off;
 const allowed=()=>{try{return !dead&&document.visibilityState==='visible'&&isAuthorized()===true}catch{return false}};
 const close=()=>{if(dead)return;dead=true;draft=null;transport.revoke();input?.cancel();output?.dispose();document.removeEventListener('visibilitychange',hide);window.removeEventListener('pagehide',close);try{off?.()}catch{}};
 const hide=()=>{if(document.visibilityState!=='visible'){draft=null;input?.cancel()}};
 try{
  off=subscribeRevocation(close);if(typeof off!=='function'||dead)throw Error('revoked');
  output=mountOwnerVoice({invoke:transport.invoke,show,voice,document,window,isAuthorized:allowed,subscribeRevocation});
  input=localSpeech({Recognition,authorized:allowed,visible:()=>document.visibilityState==='visible',review:t=>{if(allowed()){draft=t;review(t)}}});
  document.addEventListener('visibilitychange',hide);window.addEventListener('pagehide',close);
  if(!allowed())throw Error('authorization');
 }catch(e){close();throw e}
 const send=async text=>{if(!allowed()||typeof text!=='string'||!text.trim()||text.length>1000)return false;draft=null;input.cancel();return output.submit(text)};
 return Object.freeze({listen:()=>{if(!allowed())return Promise.resolve(false);draft=null;return input.start()},submitReviewed:text=>draft===null?Promise.resolve(false):send(text),submitTyped:send,speak:()=>allowed()&&output.speak(),dispose:close});
}
