// Explicit user gesture only. Never starts recognition or sends a transcript.
export function bindLocalPack({button,status,Recognition,authorized,visible,subscribeRevocation,language='en-US'}){
 let disposed=false,busy=false,epoch=0;
 const active=()=>{try{return !disposed&&authorized()===true&&visible()===true}catch{return false}};
 const revoke=()=>{epoch++;button.disabled=true;status.textContent='Voice unavailable'};
 const click=async()=>{if(!active()||busy)return;busy=true;const id=++epoch;button.disabled=true;
 try{const args={langs:[language],processLocally:true};if(typeof Recognition?.available!=='function'||typeof Recognition?.install!=='function')throw Error('unsupported');
 const a=await Recognition.available(args);if(id!==epoch||!active())return;
 if(a==='available'){status.textContent='Local language pack ready';return}
 if(a!=='downloadable'){status.textContent='Local language pack unavailable';return}
 status.textContent='Installing local language pack';
 const ok=await Recognition.install(args);if(id!==epoch||!active())return;
 const after=await Recognition.available(args);if(id!==epoch||!active())return;
 status.textContent=ok===true&&after==='available'?'Local language pack ready':'Local language pack unavailable';
 }catch{if(id===epoch&&active())status.textContent='Local language pack unavailable'}finally{busy=false;if(id===epoch&&active())button.disabled=false}};
 button.addEventListener('click',click);const off=subscribeRevocation(revoke);return()=>{disposed=true;revoke();off();button.removeEventListener('click',click)};
}
