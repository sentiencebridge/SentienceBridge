// Local speech only; explicit review and no automatic transport.
export function localSpeech({Recognition,authorized,visible,review,language='en-US'}){
 if(typeof authorized!=='function'||typeof visible!=='function'||typeof review!=='function')throw Error('configuration');
 let active=null,epoch=0;
 function permitted(){try{return authorized()===true&&visible()===true}catch{return false}}
 function cancel(){epoch++;const r=active;active=null;if(r)try{r.abort()}catch{}}
 async function start(){
  if(active||!permitted()||typeof Recognition!=='function'||typeof Recognition.available!=='function')return false;
  const id=++epoch;
  try{if(await Recognition.available({langs:[language],processLocally:true})!=='available'||id!==epoch||!permitted())return false;
   const r=new Recognition();if(!('processLocally' in r))return false;r.processLocally=true;if(r.processLocally!==true)return false;r.lang=language;r.continuous=false;r.interimResults=false;active=r;
   r.onresult=e=>{if(id!==epoch||active!==r||!permitted())return;const x=e.results?.[e.resultIndex??0];const t=x?.[0]?.transcript;if(x?.isFinal&&typeof t==='string'&&t.trim()&&t.length<=1000){cancel();review(t.trim())}};
   r.onerror=()=>{if(active===r)cancel()};r.onend=()=>{if(active===r){active=null;epoch++}};r.start();return true;
  }catch{if(id===epoch)cancel();return false}
 }
 return Object.freeze({start,cancel});
}
