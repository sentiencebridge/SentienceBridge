import {emptyChangeDetector,establishBaseline,observeError,cautiousConfidence} from './cognitive-change-detector.mjs';
const brier=rows=>rows.reduce((sum,r)=>sum+(r.confidence-r.actual)**2,0)/rows.length;
export function runDriftEvaluation(){
 const scenarios=[
  {name:'stable',outcomes:Array(24).fill(1),expectedShiftAt:null},
  {name:'abrupt-reversal',outcomes:[...Array(8).fill(1),...Array(16).fill(0)],expectedShiftAt:8},
  {name:'recovery',outcomes:[...Array(8).fill(1),...Array(8).fill(0),...Array(8).fill(1)],expectedShiftAt:8}
 ];
 return scenarios.map(scenario=>{
  let detector=establishBaseline(emptyChangeDetector({windowSize:8,minSamples:6,threshold:0.3}),Array(12).fill(0.1));
  const rows=[];
  let firstAlertAt=null,alerts=0;
  scenario.outcomes.forEach((actual,index)=>{
   // Predict before observing the current result; avoid label leakage.
   const confidence=cautiousConfidence(0.9,detector);
   rows.push({index,actual,confidence,controlConfidence:0.9});
   const prior=detector.status;
   detector=observeError(detector,{id:scenario.name+'_'+index,error:(0.9-actual)**2});
   if(prior!=='possible-drift'&&detector.status==='possible-drift'){
    alerts++;if(firstAlertAt===null)firstAlertAt=index;
   }
  });
  return {scenario:scenario.name,synthetic:true,count:rows.length,firstAlertAt,delay:scenario.expectedShiftAt===null?null:firstAlertAt===null?null:firstAlertAt-scenario.expectedShiftAt+1,alerts,controlBrier:brier(rows.map(r=>({confidence:r.controlConfidence,actual:r.actual}))),adjustedBrier:brier(rows),finalStatus:detector.status};
 });
}
