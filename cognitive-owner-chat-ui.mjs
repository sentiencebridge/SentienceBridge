import {createClient} from 'https://esm.sh/@supabase/supabase-js@2.49.10';
const url='https://gcxtkiefwfvgzosxmage.supabase.co';
const client=createClient(url,'sb_publishable_Uf7QBERzFLGtYq1OMe_4Gg_xYxDYedm',{auth:{flowType:'pkce',detectSessionInUrl:true}});
const status=document.getElementById('chat-status'),login=document.getElementById('login-form'),panel=document.getElementById('chat-panel'),signout=document.getElementById('signout'),log=document.getElementById('chat-log');
let context={terms:[]};
let chatGeneration=0,authGeneration=0,ownerAuthorized=false;
function clearConversation(){chatGeneration++;log.replaceChildren();context={terms:[]}}
function lockOwner(){authGeneration++;ownerAuthorized=false;login.hidden=false;panel.hidden=true;signout.hidden=true;reasoningPanel.hidden=true;clearConversation();clearReasoning()}
const reasoningPanel=document.getElementById('reasoning-panel'),reasoningEnable=document.getElementById('reasoning-enable'),reasoningForm=document.getElementById('reasoning-form'),reasoningStatus=document.getElementById('reasoning-status'),reasoningResults=document.getElementById('reasoning-results');
let previewGeneration = 0;
function clearReasoning(){previewGeneration++;reasoningEnable.checked=false;reasoningForm.hidden=true;reasoningResults.replaceChildren();reasoningStatus.textContent='Preview disabled.'}

function line(label,message){const p=document.createElement('p');p.className='message '+(label==='You'?'mine':'bot');const meta=document.createElement('span');meta.className='meta';meta.textContent=label+' · '+new Date().toLocaleTimeString([],{hour:'numeric',minute:'2-digit'});p.append(meta,document.createTextNode(message));log.append(p);log.scrollTop=log.scrollHeight}
async function refresh(){const generation=++authGeneration;let user=null;try{const result=await client.auth.getUser();user=result.error?null:result.data?.user}catch{}if(generation!==authGeneration)return;const authorized=user?.email==='contact@sentiencebridge.org'&&!!user.email_confirmed_at;ownerAuthorized=authorized;login.hidden=!!authorized;panel.hidden=!authorized;signout.hidden=!authorized;reasoningPanel.hidden=!authorized;if(!authorized)clearReasoning();status.textContent=authorized?'Authenticated owner session. Private conversation enabled.':'Sign in with the verified owner account to access private memories.';if(!authorized)clearConversation()}
login.addEventListener('submit',async e=>{e.preventDefault();const email=document.getElementById('owner-email').value.trim();if(email!=='contact@sentiencebridge.org'){status.textContent='This interface is restricted to the project owner.';return}status.textContent='Requesting sign-in email…';const {error}=await client.auth.signInWithOtp({email,options:{emailRedirectTo:location.origin+location.pathname,shouldCreateUser:false}});status.textContent=error?'Sign-in email could not be sent. Check authentication configuration.':'Check your email for a sign-in link.'});
document.getElementById('clear-chat').addEventListener('click',()=>{clearConversation();document.getElementById('chat-question').focus()});
signout.addEventListener('click',async()=>{lockOwner();status.textContent='Signing out…';try{const {error}=await client.auth.signOut();if(error)throw error;status.textContent='Signed out.'}catch{status.textContent='Sign-out could not be confirmed. Private panels are locked; retry or reload.'}});
document.getElementById('chat-form').addEventListener('submit',async e=>{e.preventDefault();const input=document.getElementById('chat-question');const question=input.value.trim();if(!question||!ownerAuthorized)return;const button=e.target.querySelector('button');if(button.disabled)return;const generation=chatGeneration;input.value='';line('You',question);button.disabled=true;try{const {data,error}=await client.functions.invoke('cognitive-owner-chat',{body:{question,context}});if(generation!==chatGeneration||!ownerAuthorized)return;if(error||!data||typeof data.answer!=='string')throw Error('Chat request failed');line('Cognitive Lab',data.answer);
 const sources=Array.isArray(data.sources)?data.sources.slice(0,3):[];
 const evidence=document.createElement('p');evidence.className='message bot';evidence.style.fontSize='.85rem';
 evidence.append(document.createTextNode(sources.length?'Retrieved memory sources: ':'No matching memory sources. '));
 for(const [i,source] of sources.entries()){
  if(i)evidence.append(document.createTextNode(' · '));
  const sourceUrl=typeof source?.url==='string'?source.url:'';
  let safeUrl=null;try{const u=new URL(sourceUrl);if(u.protocol==='https:')safeUrl=u.href}catch{}
  if(safeUrl){const link=document.createElement('a');link.href=safeUrl;link.target='_blank';link.rel='noopener noreferrer';link.textContent='Source '+(i+1);evidence.append(link)}
  else evidence.append(document.createTextNode('Stored memory '+(i+1)+' (no public link)'));
 }
 evidence.append(document.createTextNode(' · Retrieved claims are not independently verified.'));
 log.append(evidence);log.scrollTop=log.scrollHeight;
 context=data.context||{terms:[]}}catch{if(generation===chatGeneration&&ownerAuthorized)line('System','Unable to retrieve an authenticated response. Please try again.')}finally{button.disabled=false;if(ownerAuthorized)input.focus()}});
client.auth.onAuthStateChange((event)=>{if(event==='SIGNED_OUT'){lockOwner();status.textContent='Signed out.';return}queueMicrotask(refresh)});refresh();

// This is only a UI opt-in. The separate Edge Function enforces owner authorization.
reasoningEnable.addEventListener('change',()=>{previewGeneration++;reasoningForm.hidden=!reasoningEnable.checked;reasoningResults.replaceChildren();reasoningStatus.textContent=reasoningEnable.checked?'Preview enabled for this session.':'Preview disabled.'});
reasoningForm.addEventListener('submit',async e=>{
 e.preventDefault();if(!reasoningEnable.checked||reasoningPanel.hidden)return;
 const start=document.getElementById('reasoning-start').value.trim(),end=document.getElementById('reasoning-end').value.trim();if (!start || !end) {
   reasoningResults.replaceChildren();
   reasoningStatus.textContent = 'Enter both concepts before searching.';
   return;
 }
 const generation = previewGeneration;
 const button=e.target.querySelector('button');button.disabled=true;reasoningResults.replaceChildren();reasoningStatus.textContent='Searching source-backed relationships…';
 try{
  const {data,error}=await client.functions.invoke('cognitive-owner-evidence',{body:{start,end}});
  if (generation !== previewGeneration) return;
  if(error||data?.status!=='experimental'||!Array.isArray(data.paths))throw Error('Reasoning unavailable');
  reasoningStatus.textContent=data.paths.length+' evidence path(s) found. These are source claims, not verified conclusions.';
  if(!data.paths.length){const p=document.createElement('p');p.textContent='No supported path found between those concepts.';reasoningResults.append(p)}
  for(const path of data.paths.slice(0,10)){
   const article=document.createElement('article');const summary=document.createElement('p');summary.textContent=(path.relation||[]).map(e=>[e.subject, e.modality === 'possible' ? 'may' : '', e.predicate, e.object].filter(Boolean).join(' ')).join(' → ');article.append(summary);
   const caveat=document.createElement('p');caveat.textContent=path.caveat||'Evidence path is not an independently verified conclusion.';article.append(caveat);
   for(const ev of (path.evidence||[])){
    const quote=document.createElement('p');quote.textContent='Source claim: '+String(ev.quote||'');article.append(quote);
    if(typeof ev.source==='string'&&/^https:\/\//i.test(ev.source)){try{const u=new URL(ev.source);if(u.protocol==='https:'){const a=document.createElement('a');a.href=u.href;a.target='_blank';a.rel='noopener noreferrer';a.textContent='Open source';article.append(a)}}catch{}}
   }
   const disputed = (data.contradictions || []).some(flag =>
     path.relation.some(edge => edge.subject === flag.subject && edge.object === flag.object));
   if (disputed) {
     const warning = document.createElement('p');
     warning.textContent = 'Sources disagree about this relationship.';
     article.append(warning);
   }
   reasoningResults.append(article);
  }
 }catch{if (generation === previewGeneration) reasoningStatus.textContent='Unable to retrieve owner-only evidence. Please try again.'}finally{button.disabled=false}
});
