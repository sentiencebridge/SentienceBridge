import {cases,publicRows,evaluateReciprocal} from './reciprocal-proposals.mjs';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';
import {join} from 'node:path';
const [mode,dir]=process.argv.slice(2);
if(!dir||!['export','evaluate'].includes(mode))throw Error('Invalid arguments');
mkdirSync(dir,{recursive:true});
const cs=cases();
if(mode==='export'){
 writeFileSync(join(dir,'prompts.json'),JSON.stringify(publicRows(cs)));
 console.log(JSON.stringify({phase:'export',rows:cs.length}));
}else{
 const records=JSON.parse(readFileSync(join(dir,'neural.json'),'utf8'));
 if(records.length!==cs.length||new Set(records.map(r=>r.id)).size!==cs.length)throw Error('Invalid output coverage');
 const {rows,...summary}=evaluateReciprocal(cs,Object.fromEntries(records.map(r=>[r.id,r.actual])));
 console.log(JSON.stringify(summary));
 console.log(JSON.stringify({actualExamples:rows.filter(r=>r.mode==='gated').slice(0,6)}));
 const example=rows.find(r=>r.mode==='gated'&&r.overridden);
 if(example)console.log(JSON.stringify({overrideExample:example}));
 writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));
 writeFileSync(join(dir,'trials.json'),JSON.stringify(rows,null,2));
}
