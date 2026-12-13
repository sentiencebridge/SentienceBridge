// Local-only, explicit activation. This adapter never submits a transcript or stores audio.
export function voiceController(env, {draft, status}) {
 let active=null, epoch=0;
 function cancel(){epoch++; const r=active; active=null; try{r?.abort();}catch{} try{env.speechSynthesis?.cancel();}catch{} status('Voice stopped');}
 function listen(){
  cancel(); const R=env.SpeechRecognition||env.webkitSpeechRecognition;
  if(typeof R!=='function'){status('Local recognition unavailable; type instead');return false;}
  try{
   const r=new R(); if(!('processLocally' in r)){status('Local recognition unavailable; type instead');return false;}
   r.processLocally=true; if(r.processLocally!==true){status('Local recognition unavailable; type instead');return false;}
   r.lang='en-US';r.continuous=false;r.interimResults=false; const id=epoch;active=r;
   r.onresult=e=>{if(id!==epoch||active!==r)return; const t=e.results?.[0]?.[0]?.transcript; if(typeof t==='string'&&t.trim()){draft(t.trim().slice(0,1000));status('Review transcript before sending');}};
   r.onerror=()=>{if(id===epoch&&active===r){active=null;status('Local recognition failed; type instead');}};
   r.onend=()=>{if(id===epoch&&active===r)active=null;};r.start();return true;
  }catch{active=null;status('Local recognition unavailable; type instead');return false;}
 }
 function speak(text){
  cancel();const synth=env.speechSynthesis,U=env.SpeechSynthesisUtterance;
  if(typeof text!=='string'||!text.trim()||text.length>4000||!synth||typeof U!=='function')return false;
  try{const v=synth.getVoices().find(v=>v.localService===true&&v.lang?.startsWith('en'));if(!v){status('Local voice unavailable; read text instead');return false;}
   const u=new U(text);u.voice=v;const id=epoch;u.onend=()=>{if(id===epoch)status('Speech finished');};u.onerror=()=>{if(id===epoch)status('Speech unavailable');};synth.speak(u);status('Speaking locally');return true;
  }catch{status('Speech unavailable');return false;}
 }
 return {listen,speak,cancel};
}
