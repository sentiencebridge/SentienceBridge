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
import {broadcast} from './cognitive-workspace.mjs';
import {getNextOpenQuestion, recordResearchAttempt} from './cognitive-open-questions.mjs';
import {rankOpenQuestions, generateSelfQuestions, getCuriositySummary} from './cognitive-curiosity.mjs';

const path=process.env.COGNITIVE_STATE_PATH||'cognitive-state.json';
let s;
try{s=JSON.parse(await readFile(path,'utf8'))}catch(e){if(e.code!=='ENOENT')throw e;s={id:randomUUID(),created:new Date().toISOString(),cycle:0,graph:{},neural:{},language:{},memory:[],searched:[],frontier:['Aesthetics','Curiosity','Epistemology','Social connection']}}

// Update persistent self-model every cycle
updateSelfModel(s);
broadcast(s, 'self-model', `Cycle ${s.cycle + 1} self-model updated. Memories: ${Array.isArray(s.memory) ? s.memory.length : 0}`);

// Curiosity: generate a small number of self-questions every 10 cycles
if ((s.cycle + 1) % 10 === 0) {
  const newQs = generateSelfQuestions(s, 1);
  if (newQs.length) broadcast(s, 'curiosity', `Generated ${newQs.length} self-question(s)`);
}

// Prefer ranked open questions over normal frontier
const ranked = rankOpenQuestions(s, s.cycle);
const openQ = ranked[0] || null;
let topic = null;
let researchSource = 'frontier';
if (openQ) {
  topic = openQ.text;
  researchSource = 'open-question';
  broadcast(s, 'curiosity', `Prioritizing (score ${openQ.rankScore}): ${topic.slice(0, 100)}`);
} else {
  topic = s.frontier.find(t => !s.searched.includes(t));
}

// Recall prior research before the next investigation. This is retrieval, not understanding.
if(topic){
 const recallResult=reflectOnMemory(s,topic,{limit:5});
 s.lastRecall={topic,cycle:s.cycle+1,status:recallResult.status,evidence:recallResult.evidence.map(({index,source,score,matched})=>({index,source,score,matched}))};
 broadcast(s, 'recall', `Recalled ${recallResult.evidence?.length || 0} items for topic: ${topic.slice(0, 80)}`);
}
let researched = 0;
if(topic&&s.searched.length<1000){
 const url=new URL('https://en.wikipedia.org/w/api.php');
 url.search=new URLSearchParams({action:'query',generator:'search',gsrsearch:topic,gsrlimit:'3',prop:'extracts',exintro:'1',explaintext:'1',exchars:'600',format:'json'});
 const response=await fetch(url,{signal:AbortSignal.timeout(15000),headers:{'User-Agent':'SentienceBridge-CognitiveLab/0.16 (https://sentiencebridge.org)'}});
 if(!response.ok)throw Error('Research HTTP '+response.status);
 const data=await response.json();
 for(const p of Object.values(data.query?.pages||{})){if(typeof p.extract!=='string')continue;const t=p.title+': '+p.extract;train(s.neural,learn(s.graph,t));learnLanguage(s.language,t);s.memory.push({text:t,source:'https://en.wikipedia.org/?curid='+p.pageid,time:new Date().toISOString()});if(typeof p.title==='string'&&p.title.length<=150&&!s.frontier.includes(p.title)&&s.frontier.length<1000)s.frontier.push(p.title); researched++;}
 if (researchSource === 'frontier') s.searched.push(topic);
 s.memory=s.memory.slice(-500);
 if (researched > 0) broadcast(s, 'research', `Researched (${researchSource}) "${topic.slice(0, 80)}" — added ${researched} memories`);
}

// Record outcome for open question
if (openQ) {
  const outcome = researched > 0 ? 'partial' : 'unresolved';
  recordResearchAttempt(s, openQ.id, s.cycle + 1, outcome, researched > 0 ? `Added ${researched} memories` : 'No results');
  broadcast(s, 'curiosity', `Outcome: ${outcome} (attempts: ${openQ.attempts})`);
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
  broadcast(s, 'self-reflection', `Generated self-reflection at cycle ${s.cycle + 1}`);
}

// Self-Model V1 benchmark (every 10 cycles)
if ((s.cycle + 1) % 10 === 0) {
  s.lastSelfModelBenchmark = runSelfModelBenchmark(s);
  broadcast(s, 'benchmark', `Self-model benchmark: ${s.lastSelfModelBenchmark.passed}/${s.lastSelfModelBenchmark.total}`);
}

// Change-detection test (every 20 cycles)
if ((s.cycle + 1) % 20 === 0) {
  const testResult = runChangeDetectionTest(s, 'wikipedia research');
  s.lastChangeDetectionTest = testResult;
  broadcast(s, 'change-detection', `Change detection test: ${testResult.pass ? 'pass' : 'fail'}`);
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
  researchSource,
  openQuestions: Array.isArray(s.openQuestions) ? s.openQuestions.length : 0,
  curiosity: getCuriositySummary(s),
  recallMatches:s.lastRecall?.evidence?.length??0,
  selfReflection:!!s.lastSelfReflection,
  selfModelBenchmark:s.lastSelfModelBenchmark ? `${s.lastSelfModelBenchmark.passed}/${s.lastSelfModelBenchmark.total}` : null,
  changeDetection:s.lastChangeDetectionTest ? (s.lastChangeDetectionTest.pass ? 'pass' : 'fail') : null,
  workspaceSize: Array.isArray(s.workspace) ? s.workspace.length : 0
}));
