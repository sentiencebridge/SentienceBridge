import {buildLanguageCorpus} from './cognitive-language-corpus.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,diagnostics,...summary}=buildLanguageCorpus();
console.log(JSON.stringify(summary));
for(const intent of ['assessment','uncertainty','evidence','research']){
 const row=rows.find(r=>r.split==='test'&&r.intent===intent&&r.context.assessment==='provenance-undetermined');
 if(row)console.log(JSON.stringify({example:{question:row.question,answer:row.answer,assessment:row.context.assessment}}));
}
const dir=process.argv[2]||'/tmp/cognitive-language';mkdirSync(dir,{recursive:true});
for(const split of ['train','validation','test'])writeFileSync(join(dir,split+'.jsonl'),rows.filter(r=>r.split===split).map(r=>JSON.stringify(r)).join('\n')+'\n');
writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));
writeFileSync(join(dir,'diagnostics.json'),JSON.stringify(diagnostics,null,2));
