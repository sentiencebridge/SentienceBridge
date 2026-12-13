// Local, bounded Genesis V108 NPC decoder. Only reads authoritative game state.
export async function openNpc(ort){const data=await(await fetch('./npc-vocab.json',{cache:'no-store'})).json(),session=await ort.InferenceSession.create('./npc.onnx',{executionProviders:['wasm']});return {data,session};}
export function encode(data,name,state,count,question){if(!data.names.includes(name)||!data.states.includes(state)||!data.counts.includes(count)||!data.questions.includes(question))return null;const w=[name,state,count,...question.split(' ')],pad=data.vocab.indexOf('<pad>'),x=w.map(t=>data.vocab.indexOf(t));return x.includes(-1)||x.length>10?null:[...x,...Array(10-x.length).fill(pad)];}
export async function decode(ort,model,x){if(!Array.isArray(x)||x.length!==10)return null;const v=model.data.vocab,pad=v.indexOf('<pad>'),bos=v.indexOf('<bos>'),eos=v.indexOf('<eos>'),prefix=Array(8).fill(pad);prefix[0]=bos;const out=[];
 for(let i=0;i<8;i++){const p=await model.session.run({context:new ort.Tensor('int64',BigInt64Array.from(x,BigInt),[1,10]),prefix:new ort.Tensor('int64',BigInt64Array.from(prefix,BigInt),[1,8])});const row=Array.from(p.logits.data.slice(i*v.length,(i+1)*v.length));if(row.length!==v.length||!row.every(Number.isFinite))return null;const k=row.indexOf(Math.max(...row));out.push(k);if(k===eos)return out;if(k===pad||k===bos||i===7)return null;prefix[i+1]=k;}return null;}
export async function npcReply(ort,model,{name,state,kills},question){const count=model.data.counts[Math.min(3,Math.max(0,kills))],q=typeof question==='string'?question.toLowerCase().trim().replace(/[?!.]$/,''):'';const x=encode(model.data,name,state,count,q);if(!x)return null;const ids=await decode(ort,model,x);if(!ids)return null;const out=ids.slice(0,-1).map(i=>model.data.vocab[i]).join(' '),i=model.data.questions.indexOf(q);
 // Verify generated proposition against current state. The checker never supplies replacement text.
 const valid=i<2?(state==='complete'?out==='you protected the grove':out==='protect the grove from undead'):i<4?out===('you defeated '+count+' undead quest '+state):out==='i am '+name;
 // The bounded model cannot state exact kills above three. Do not misrepresent the count.
 if(i>=2&&i<4&&(!Number.isSafeInteger(kills)||kills<0||kills>3))return null;
 return valid?out:null;
}
