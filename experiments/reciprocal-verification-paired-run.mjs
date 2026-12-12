import {readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {pairedRoots,bootstrap} from './reciprocal-verification-paired.mjs';
const dir=process.argv[2],rows=JSON.parse(readFileSync(join(dir,'diagnostic_rows.json'),'utf8'));
const results=[.01,.05,.15].flatMap(cost=>['lexical','neural','neutral'].map(base=>({cost,base,...bootstrap(pairedRoots(rows,base,base+'_check',cost))})));
const summary={protocol:'verification-paired-audit-v1',results,caveat:'V25 frozen previously inspected synthetic roots; root-cluster bootstrap averages two status cues and two research costs. Descriptive pointwise intervals, no multiplicity adjustment or independent replication.'};
console.log(JSON.stringify(summary));writeFileSync(join(dir,'paired_summary.json'),JSON.stringify(summary,null,2));
