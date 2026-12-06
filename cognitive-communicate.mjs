import {readFile} from 'node:fs/promises';
import {investigate} from './local-reasoning.mjs';
const question=(process.env.COGNITIVE_QUESTION||'').trim();
if(!question||question.length>500)throw Error('Question must contain 1–500 characters');
const state=JSON.parse(await readFile(process.env.COGNITIVE_STATE_PATH,'utf8'));
const memory=(state.memory||[]).map(m=>({...m,type:m.type||'research'}));
const result=investigate({...state,memory},question);
const evidence=result.evidence.map(e=>({...e,source:memory.find(m=>m.text===e.text)?.source||null}));
console.log(JSON.stringify({question,cycle:state.cycle,answer:evidence.length?'I found potentially relevant records in my research memory.':'I have not found relevant evidence in my retained memory.',evidence,missing:result.missing,associations:result.associations,limitation:result.limitation},null,2));
