import {test} from 'node:test';import assert from 'node:assert/strict';
// Caller must supply verified owner consent; no remote fallback or automatic install.
export function startLocalRecognition({Recognition,lang,ready,consent,secure,visible}){if(!ready||consent!==true||secure!==true||visible!==true||typeof Recognition!=='function'||typeof lang!=='string'||!lang)return null;let r;try{r=new Recognition();if(!('processLocally' in r))return null;r.processLocally=true;if(r.processLocally!==true)return null;r.lang=lang;r.continuous=false;r.interimResults=false;r.start();return Object.freeze({stop(){r.abort()}})}catch{return null}}
class R{constructor(){this.processLocally=false}start(){assert.equal(this.processLocally,true);assert.equal(this.continuous,false)}abort(){}}
const o={Recognition:R,lang:'en-US',ready:true,consent:true,secure:true,visible:true};
test('explicit local-only recognition start',()=>assert(startLocalRecognition(o)));
test('no consent means no constructor',()=>assert.equal(startLocalRecognition({...o,consent:false,Recognition:class{constructor(){throw Error('must not construct')}}}),null));
test('no local capability fails closed',()=>assert.equal(startLocalRecognition({...o,Recognition:class{start(){throw Error('must not start')}}}),null));
