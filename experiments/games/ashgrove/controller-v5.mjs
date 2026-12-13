// Standard-layout controllers only. Neutral rearm on connection, focus loss or disconnect.
const neutral={x:0,z:0,attack:false,dodge:false,interact:false,heal:false,style:0};
const axis=n=>Number.isFinite(n)&&Math.abs(n)>.2?Math.sign(n)*Math.min(1,(Math.abs(n)-.2)/.8):0;
export function controller(){let id=null,armed=false,prev=[];return {reset(){id=null;armed=false;prev=[];},read(pads,enabled=true){
 const p=Array.from(pads||[]).find(p=>p?.connected&&p.mapping==='standard');if(!enabled||!p){this.reset();return {...neutral};}
 const identity=p.index+':'+p.id;if(id!==identity){id=identity;armed=false;prev=[];}
 const keys=Array.from(p.buttons||[],b=>!!b?.pressed),x=axis(p.axes?.[0]),z=axis(p.axes?.[1]);
 if(!armed){if(!x&&!z&&!keys.some(Boolean)){armed=true;prev=keys;}return {...neutral};}
 const edge=i=>!!keys[i]&&!prev[i];const o={x,z,attack:!!keys[7]||!!keys[0],dodge:!!keys[1],interact:edge(2),heal:edge(3),style:edge(5)?1:edge(4)?-1:0};prev=keys;return o;
 }}}
