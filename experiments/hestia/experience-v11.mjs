// V11: read-only multi-domain observations derived exclusively from replay.
import {restoreHestia} from './runtime.mjs';
import {createHash} from 'node:crypto';
export function experienceRecords(c,w,j,asOf=128){
 if(!Number.isInteger(asOf)||asOf<0||asOf>128)throw Error('cutoff');
 const verified=restoreHestia(c,w,j).exportJournal();
 const records=[];
 for(const e of verified.events){if(e.sequence>asOf)break;let properties=null,domain=null;
 if(e.action.type==='create'){domain='studio';const a=e.observation.artifact.at(-1);properties={color:a.color,shape:a.shape}}
 if(e.action.type==='observe'&&e.room==='garden'){domain='garden';properties={daylight:e.observation.simulatedDaylight}}
 if(e.action.type==='read'){domain='library';properties={concept:e.observation.concept.id,claimClass:e.observation.claimClass}}
 if(e.action.type==='experiment'){domain='lab';properties={plantA:e.observation.after[0],plantB:e.observation.after[1]}}
 if(properties)records.push(Object.freeze({sequence:e.sequence,domain,properties:Object.freeze(properties),evidenceId:'hestia-v11:'+createHash('sha256').update(JSON.stringify(e)).digest('hex'),scope:'toy-simulation'}));
 }
 return Object.freeze({records:Object.freeze(records),authority:false,ingestion:false});
}
