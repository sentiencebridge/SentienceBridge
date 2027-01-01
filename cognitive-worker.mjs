import {readFile,writeFile,rename} from 'node:fs/promises';
import {randomUUID} from 'node:crypto';
import {learn} from './associative-learning.mjs';
import {train} from './neural-learning.mjs';
import {learnLanguage} from './language-learning.mjs';
import {reflectOnMemory} from './cognitive-memory-recall.mjs';
import {reflectAndPlan,addCuriosity} from './cognitive-metacognition.mjs';
import {reasonAndJournal} from './cognitive-reasoning.mjs';
import {recordAdvice} from './cognitive-self-improvement.mjs';
import {benchmarkNativeQA} from './cognitive-native-benchmark.mjs';
import {updateSelfModel, generateSelfReflection} from './cognitive-self-model.mjs';
import {runSelfModelBenchmark, runChangeDetectionTest} from './cognitive-self-model-benchmark.mjs';

const path=process.env.COGNITIVE_STATE_PATH||'cognitive-state.json';
let s;
try{s=JSON.parse(await readFile(path,'utf8'))}catch(e){if(e.code!=='ENOENT')throw e;s={id:randomUUID(),created:new Date().toISOString(),cycle:0,graph:{},neural:{},language:{},memory:[],searched:[],frontier:['Aesthetics','Curiosity','Epistemology','Social connection']}}

// Update persistent self-model every cycle
updateSelfModel(s);

const topic=s.frontier.find(t=>!s.searched.includes(t));
// Recall prior research before the next investigation. This is retrieval, not understanding.
if(topic){
 const recallResult=reflectOnMemory(s,topic,{limit:5});
 s.lastRecall={topic,cycle:s.cycle+1,status:recallResult.status,evidence:recallResult.evidence.map(({index,source,score,matched})=>({index,source,score,matched}))};
}
if(topic&&s.searched.length<1000){
 const url=new URL('https://en.wikipedia.org/w/api.php');
 url.search=new URLSearchParams({action:'query',generator:'search',gsrsearch:topic,gsrlimit:'3',prop:'extracts',exintro:'1',explaintext:'1',exchars:'600',format:'json'});
 const response=await fetch(url,{signal:AbortSignal.timeout(15000),headers:{'User-Agent':'SentienceBridge-CognitiveLab/0.16 (https://sentiencebridge.org)'}});
 if(!response.ok)throw Error('Research HTTP '+response.status);
 const data=await response.json();
 for(const p of Object.values(data.query?.pages||{})){if(typeof p.extract!=='string')continue;const t=p.title+': '+p.extract;train(s.neural,learn(s.graph,t));learnLanguage(s.language,t);s.memory.push({text:t,source:'https://en.wikipedia.org/?curid='+p.pageid,time:new Date().toISOString()});if(typeof p.title==='string'&&p.title.length<=150&&!s.frontier.includes(p.title)&&s.frontier.length<1000)s.frontier.push(p.title)}
 s.searched.push(topic);s.memory=s.memory.slice(-500);
}
// Evaluate retrieved evidence and queue a bounded, auditable follow-up question.
s.lastReflection=reflectAndPlan(s);
s.lastReflection.questionsAdded=addCuriosity(s,s.lastReflection,{maxNew:1});
s.lastReasoning=reasonAndJournal(s);
recordAdvice(s);
s.lastLanguageBenchmark=benchmarkNativeQA();

// Periodic self-reflection (every 5 cycles)
if ((s.cycle + 1) % 5 === 0) {
  s.lastSelfReflection = generateSelfReflection(s);
}

// Self-Model V1 benchmark (every 10 cycles)
if ((s.cycle + 1) % 10 === 0) {
  s.lastSelfModelBenchmark = runSelfModelBenchmark(s);
}

// Change-detection test (every 20 cycles) — restores capability afterward so it doesn't permanently alter the model
if ((s.cycle + 1) % 20 === 0) {
  const testResult = runChangeDetectionTest(s, 'wikipedia research');
  s.lastChangeDetectionTest = testResult;
  // Restore the capability so the simulation doesn't stick
  if (s.selfModel && Array.isArray(s.selfModel.capabilities) && !s.selfModel.capabilities.includes('wikipedia research')) {
    s.selfModel.capabilities.push('wikipedia research');
    s.selfModel.lastChangeNote = (s.selfModel.lastChangeNote || '') + ' (restored after test)';
  }
}

s.cycle++;s.updated=new Date().toISOString();
await writeFile(path+'.tmp',JSON.stringify(s),{mode:0o600});await rename(path+'.tmp',path);
console.log(JSON.stringify({
  id:s.id,
  cycle:s.cycle,
  memories:s.memory.length,
  topic:topic||null,
  recallMatches:s.lastRecall?.evidence?.length??0,
  selfReflection:!!s.lastSelfReflection,
  selfModelBenchmark:s.lastSelfModelBenchmark ? `${s.lastSelfModelBenchmark.passed}/${s.lastSelfModelBenchmark.total}` : null,
  changeDetection:s.lastChangeDetectionTest ? (s.lastChangeDetectionTest.pass ? 'pass' : 'fail') : null
}));
