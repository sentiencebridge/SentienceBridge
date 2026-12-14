import {voiceTurn} from './voice-turn-v158.mjs';import {bindVoiceLifecycle} from './voice-lifecycle-v159.mjs';
// A single mounted voice session. The supplied authenticated owner transport remains the security boundary.
// Revocation permanently closes this session; the caller must create a fresh authenticated session.
export function mountOwnerVoice({invoke,show,voice,document,window,subscribeRevocation,isAuthorized}){
 let revoked=false;
 if(typeof isAuthorized!=='function')throw Error('authorization check required');
 const allowed=()=>{try{return !revoked&&document.visibilityState==='visible'&&isAuthorized()===true}catch{return false}};
 const turn=voiceTurn({invoke:async r=>{if(!allowed())return null;const reply=await invoke(r);return allowed()?reply:null},show,voice});
 const close=bindVoiceLifecycle({turn,document,window,subscribeRevocation:cancel=>subscribeRevocation(()=>{revoked=true;cancel();})});
 const pagehide=()=>{if(!revoked){revoked=true;turn.cancel();}};
 window.addEventListener('pagehide',pagehide);
 return Object.freeze({submit:text=>!allowed()?Promise.resolve(false):turn.submit(text),speak:()=>allowed()&&turn.speak(),dispose(){revoked=true;window.removeEventListener('pagehide',pagehide);close();}});
}
