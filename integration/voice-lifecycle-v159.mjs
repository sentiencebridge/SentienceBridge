// Local session lifecycle; owner transport remains the authorization boundary.
export function bindVoiceLifecycle({turn,document,window,subscribeRevocation}) {
 if(typeof turn?.cancel!=='function'||typeof document?.addEventListener!=='function'||typeof window?.addEventListener!=='function'||typeof subscribeRevocation!=='function')throw Error('configuration');
 let closed=false;
 const cancel=()=>{if(!closed)turn.cancel();};
 const visibility=()=>{if(document.visibilityState!=='visible')cancel();};
 document.addEventListener('visibilitychange',visibility);
 window.addEventListener('pagehide',cancel);
 let unsubscribe;
 try{unsubscribe=subscribeRevocation(cancel);if(typeof unsubscribe!=='function')throw Error('revocation subscription');visibility();}
 catch(e){document.removeEventListener('visibilitychange',visibility);window.removeEventListener('pagehide',cancel);try{unsubscribe?.();}finally{closed=true;turn.cancel();}throw e;}
 return ()=>{if(closed)return;closed=true;document.removeEventListener('visibilitychange',visibility);window.removeEventListener('pagehide',cancel);try{unsubscribe();}finally{turn.cancel();}};
}
