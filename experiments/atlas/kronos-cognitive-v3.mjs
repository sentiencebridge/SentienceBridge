import {pathToFileURL} from 'node:url';import {resolve} from 'node:path';import {readFileSync} from 'node:fs';
const {assessHistory}=await import(pathToFileURL(resolve(process.argv[2],'experiments/scenario-revision-runtime-v151.mjs')).href);
const x=JSON.parse(readFileSync(0,'utf8'));console.log('KRONOS_COG '+JSON.stringify(assessHistory(x.cal,x.confirmation)));
