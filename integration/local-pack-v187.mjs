// Explicit user gesture only. Never starts recognition or sends a transcript.
export function bindLocalPack({button,status,Recognition,authorized,visible,subscribeRevocation,readOwnerEpoch,requireGesture=e=>e?.isTrusted===true,language='en-US'}){
 let disposed=false,busy=false,revoked=false,epoch=0;
 let ownerEpoch;try{ownerEpoch=readOwnerEpoch()}catch{}
 const sameOwner=()=>typeof ownerEpoch==='string'&&ownerEpoch.length>0&&readOwnerEpoch()===ownerEpoch;
 const ownerActive=()=>{try{return !disposed&&!revoked&&sameOwner()&&authorized()===true}catch{return false}};
 const active=()=>{try{return ownerActive()&&visible()===true}catch{return false}};
 const revoke=()=>{revoked=true;epoch++;button.disabled=true;status.textContent='Voice unavailable'};
 const click=async(event)=>{if(!ownerActive()){revoke();return;}if(!active()||busy)return;try{if(requireGesture(event)!==true)return}catch{return}if(!ownerActive()){revoke();return}if(!active())return;busy=true;const id=++epoch;button.disabled=true;
 try{if(id!==epoch||!active()){revoke();return;}const args={langs:[language],processLocally:true};const available=Recognition?.available,install=Recognition?.install;if(typeof available!=='function'||typeof install!=='function')throw Error('unsupported');if(id!==epoch||!active()){revoke();return;}
 const a=await available.call(Recognition,args);if(id!==epoch||!active()){revoke();return;}
 if(a==='available'){status.textContent='Local language pack ready';return}
 if(a!=='downloadable'){status.textContent='Local language pack unavailable';return}
 status.textContent='Installing local language pack';
 if(id!==epoch||!active()){revoke();return;}
 const ok=await install.call(Recognition,args);if(id!==epoch||!active()){revoke();return;}
 const after=await available.call(Recognition,args);if(id!==epoch||!active()){revoke();return;}
 status.textContent=ok===true&&after==='available'?'Local language pack ready':'Local language pack unavailable';
 }catch{if(!ownerActive())revoke();else if(id===epoch&&active())status.textContent='Local language pack unavailable'}finally{busy=false;if(!active())revoke();else if(id===epoch){button.disabled=false;if(!active())revoke()}}};
 let off;try{off=subscribeRevocation(revoke);if(typeof off!=='function')throw Error('missing unsubscribe')}catch{revoke();return()=>{disposed=true;revoke()}}if(!active())revoke();else {button.disabled=false;if(!active())revoke()}button.addEventListener('click',click);return()=>{if(disposed)return;disposed=true;revoke();button.removeEventListener('click',click);try{off()}catch{}};
}
