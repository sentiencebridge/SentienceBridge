import {localSpeech} from './local-speech-v164.mjs';
import {mountOwnerVoice} from './owner-voice-v163.mjs';
// Explicit reviewed transcript submission, no automatic speech or transport.
export function conversationalVoice({Recognition,document,window,isAuthorized,subscribeRevocation,invoke,show,voice,review}){
 let dead=false,transcript=null;
 const authorized=()=>{try{return !dead&&isAuthorized()===true}catch{return false}};
 const output=mountOwnerVoice({document,window,isAuthorized:authorized,subscribeRevocation,invoke,show,voice});
 const input=localSpeech({Recognition,authorized,visible:()=>document.visibilityState==='visible',review:t=>{transcript=t;review(t)}});
 const clear=()=>{transcript=null;input.cancel()};
 const hide=()=>{if(document.visibilityState!=='visible')clear()};
 const revoke=()=>{dead=true;clear();output.dispose()};
 const unsubscribe=subscribeRevocation(revoke);
 document.addEventListener('visibilitychange',hide);window.addEventListener('pagehide',revoke);
 return Object.freeze({listen:()=>input.start(),submitReviewed:async text=>{if(!authorized()||document.visibilityState!=='visible'||transcript===null||typeof text!=='string'||!text.trim()||text.length>1000)return false;clear();return output.submit(text)},speak:()=>output.speak(),dispose(){revoke();unsubscribe();document.removeEventListener('visibilitychange',hide);window.removeEventListener('pagehide',revoke)}});
}
