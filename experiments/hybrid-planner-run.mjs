import {runHybridBenchmark} from './hybrid-planner-benchmark.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const dir=process.argv[2]||'/tmp/hybrid-planner';mkdirSync(dir,{recursive:true});
for(const [suite,episodes] of [['original',undefined],['stress',makeHybridStressEpisodes()]]){
 const {rows,...summary}=runHybridBenchmark(episodes);
 console.log(JSON.stringify({suite,summary}));
 for(const family of ['false-consensus','expired-evidence','corrected-evidence']){
  const sample=rows.find(r=>r.family===family);if(!sample)continue;
  console.log(JSON.stringify({suite,family,examples:rows.filter(r=>r.episode===sample.episode&&r.seed===sample.seed&&['active','hybrid-one','hybrid-two'].includes(r.policy)).map(r=>({policy:r.policy,records:r.records.map(x=>({request:x.request,selection:x.selection,plan:x.plan,assessment:x.assessment,correct:x.correct}))}))}));
 }
 writeFileSync(join(dir,suite+'-summary.json'),JSON.stringify(summary,null,2));
 writeFileSync(join(dir,suite+'-traces.json'),JSON.stringify(rows,null,2));
}
