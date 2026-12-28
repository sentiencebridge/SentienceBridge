'use strict';
const $=id=>document.getElementById(id);
$('ask').addEventListener('click',async()=>{
 $('ask').disabled=true;$('status').textContent='Generating locally…';$('answer').textContent='';
 try{
  const r=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({context:$('context').value,question:$('question').value})});
  const j=await r.json();if(!r.ok)throw new Error(j.error||'Request failed');
  $('answer').textContent=j.answer||'(empty response)';
  $('status').textContent='Unverified · '+j.generated_tokens+' tokens'+(j.stopped?'':' · generation limit reached');
 }catch(e){$('status').textContent=e.message;}finally{$('ask').disabled=false;}
});
