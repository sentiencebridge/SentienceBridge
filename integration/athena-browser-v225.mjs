import {mountAthena} from './athena-controls-v225.mjs';
// Host supplies its already authenticated client and configured owner identifier.
// No credentials, speech fallback, or automatic mic activation.
export async function mountDeviceAthena({client,ownerId,window,document}){
 if(window?.isSecureContext!==true)return null;
 const Recognition=window.SpeechRecognition??window.webkitSpeechRecognition;
 const speechSynthesis=window.speechSynthesis,Utterance=window.SpeechSynthesisUtterance;
 const button=document.getElementById('probe-device'),result=document.getElementById('device-result'),send=document.getElementById('send');
 if(!button||!result||!send)return null;
 button.disabled=true;let alive=true,epoch=0;
 const session=await mountAthena({client,ownerId,window,document,Recognition,speechSynthesis,Utterance});
 if(!session?.active())return null;
 button.disabled=false;
 const dispose=()=>{if(!alive)return;alive=false;epoch++;button.disabled=true;result.textContent='';session.dispose()};
 window.addEventListener('pagehide',dispose,{once:true});
 button.onclick=async()=>{
  if(!alive||!session.active()||send.disabled)return;const ticket=++epoch;button.disabled=true;
  let state='unavailable',playback=false;
  try{if(typeof Recognition?.available==='function')state=await Recognition.available({langs:['en-US'],processLocally:true});playback=!!speechSynthesis?.getVoices?.().some(v=>v.localService===true&&v.lang.toLowerCase().startsWith('en'))}catch{}
  if(!alive||!session.active()||ticket!==epoch)return;
  if(send.disabled){button.disabled=false;return}
  result.textContent=(state==='available'?'On-device recognition available.':'On-device recognition unavailable or language pack not ready; use typed mode.')+(playback?' Local playback available.':' No local English playback voice reported.');
  button.disabled=false;
 };
 return Object.freeze({dispose});
}
