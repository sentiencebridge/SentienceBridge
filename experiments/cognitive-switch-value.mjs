// Learn paired stay/switch terminal-return differences from executed synthetic branches.
// Both continuations start from the same acquired-evidence snapshot. No grades at inference.
import {POLICIES,chooseStrategy} from './cognitive-strategy-self-model.mjs';
export const CANDIDATES=['active','one-step','two-step','hybrid-one','hybrid-two'];
const valid=c=>/^(gap|conflict|settled)\|(lifecycle|audit|reports|other)$/.test(c);
const key=(context,left,incumbent,alternative)=>[context,left,incumbent,alternative].join(':');
const pairKey=(left,incumbent,alternative)=>[left,incumbent,alternative].join(':');
export function emptySwitchModel(){return {version:1,frozen:false,grades:[],local:{},pooled:{}}}
const add=(table,k,x)=>{
 const p=table[k]||{n:0,sum:0,squares:0};
 table[k]={n:p.n+1,sum:p.sum+x,squares:p.squares+x*x};
};
const validOutcome=o=>o&&Object.keys(o).length===3&&['correct','falseCommitment','unsupportedCommitment'].every(k=>typeof o[k]==='boolean');
export const utility=o=>Number(o.correct)-.75*Number(o.falseCommitment)-.25*Number(o.unsupportedCommitment);
export function addSwitchGrade(model,g){
 if(model.version!==1||model.frozen)throw Error('Model not trainable');
 if(!g||Object.keys(g).some(k=>!['id','context','remaining','incumbent','alternative','stay','change','grader'].includes(k))||
 typeof g.id!=='string'||!/^train_[a-z0-9_-]+$/.test(g.id)||!valid(g.context)||!Number.isInteger(g.remaining)||g.remaining<1||g.remaining>3||
 !POLICIES.includes(g.incumbent)||!CANDIDATES.includes(g.alternative)||g.incumbent===g.alternative||
 !validOutcome(g.stay)||!validOutcome(g.change)||g.grader!=='synthetic:external_fixture_grader')throw Error('Invalid paired grade');
 if(model.grades.some(x=>x.id===g.id))throw Error('Duplicate paired grade');
 const delta=utility(g.change)-utility(g.stay);
 // In-place accumulator is intentionally confined to training; freeze copies it.
 model.grades.push({...structuredClone(g),delta});
 add(model.local,key(g.context,g.remaining,g.incumbent,g.alternative),delta);
 add(model.pooled,pairKey(g.remaining,g.incumbent,g.alternative),delta);
 return model;
}
export function freezeSwitch(model){return {...structuredClone(model),frozen:true}}
export function decideSwitch(model,staticModel,context,remaining,previous=null,switches=0,{cost=.08,margin=.04,maxSwitches=1}={}){
 if(!model.frozen||!staticModel.frozen||!valid(context)||!Number.isInteger(remaining)||remaining<1||remaining>4||
 (previous!==null&&!POLICIES.includes(previous))||!Number.isInteger(switches)||switches<0||
 !Number.isFinite(cost)||cost<0||!Number.isFinite(margin)||margin<0||!Number.isInteger(maxSwitches)||maxSwitches<0)throw Error('Invalid decision input');
 const incumbent=previous??chooseStrategy(staticModel,context).policy;
 const estimates=CANDIDATES.filter(a=>a!==incumbent).map(alternative=>{
  const p=model.pooled[pairKey(remaining,incumbent,alternative)]||{n:0,sum:0};
  const c=model.local[key(context,remaining,incumbent,alternative)]||{n:0,sum:0,squares:0};
  const prior=p.sum/(p.n+4);
  const gain=(c.sum+8*prior)/(c.n+8);
  return {alternative,samples:c.n,pooledSamples:p.n,estimatedGain:gain,netGain:gain-cost};
 }).sort((a,b)=>b.netGain-a.netGain||CANDIDATES.indexOf(a.alternative)-CANDIDATES.indexOf(b.alternative));
 const best=estimates.find(e=>e.samples>=4&&e.netGain>margin);
 const switched=previous!==null&&switches<maxSwitches&&!!best;
 return {policy:switched?best.alternative:incumbent,previous,context,remaining,switched,estimates,
 reason:previous===null?'initial-static-selection':switches>=maxSwitches?'switch-limit':switched?'positive-paired-net-value':'retain-incumbent'};
}
