#!/usr/bin/env node
/**
 * Fully separate rolling score reproduction for locked pairwise IPF v1.
 * Does not import production parser, fitter, state indices, or scoring helpers.
 * Recreates all 2,000 chronological forecasts and compares each per-draw
 * positional/joint Log-loss and Brier improvement with the production report.
 */
import fs from "node:fs";
import crypto from "node:crypto";

const ALPHA=3000, SWEEPS=35, STATE_COUNT=100000, POSITION_COUNT=5;
const PAIRS=[];
for(let left=0;left<5;left++)for(let right=left+1;right<5;right++)PAIRS.push([left,right]);
const EPS=Number.MIN_VALUE, TOL=5e-10;

function verify(condition,message){if(!condition)throw new Error(message);}
function readDrawHistory(source){
  const lines=source.trim().split(/\r?\n/);
  verify(lines.shift()==="period,date,winningNumber","unexpected source header");
  const history=[],periods=new Set();
  for(let lineNo=2;lineNo<lines.length+2;lineNo++){
    const fields=lines[lineNo-2].split(",");
    verify(fields.length===3,"invalid CSV width at "+lineNo);
    const [period,date,number]=fields;
    verify(/^\d{7}$/.test(period)&&/^\d{4}-\d{2}-\d{2}$/.test(date)&&/^\d{5}$/.test(number),"invalid row "+lineNo);
    verify(!periods.has(period),"duplicate period "+period);periods.add(period);
    if(history.length){
      const prior=history[history.length-1].period;
      const py=Number(prior.slice(0,4)),pn=Number(prior.slice(4));
      const cy=Number(period.slice(0,4)),cn=Number(period.slice(4));
      verify((cy===py&&cn===pn+1)||(cy===py+1&&cn===1),"period discontinuity "+prior+" -> "+period);
      verify(date>history[history.length-1].date,"non-increasing date");
    }
    history.push({period,date,number,digits:Array.from(number,c=>c.charCodeAt(0)-48)});
  }
  return history;
}
function buildIndependentStateTables(){
  // Decode each state from its decimal representation, deliberately unlike
  // the production arithmetic digit lookup.
  const positionStates=Array.from({length:5},()=>new Uint8Array(STATE_COUNT));
  const pairStates=PAIRS.map(()=>new Uint8Array(STATE_COUNT));
  for(let state=0;state<STATE_COUNT;state++){
    const digits=String(state).padStart(5,"0");
    for(let p=0;p<5;p++)positionStates[p][state]=digits.charCodeAt(p)-48;
    for(let k=0;k<PAIRS.length;k++){
      const [a,b]=PAIRS[k];
      pairStates[k][state]=(digits.charCodeAt(a)-48)*10+(digits.charCodeAt(b)-48);
    }
  }
  return {positionStates,pairStates};
}
const {positionStates,pairStates}=buildIndependentStateTables();

function deriveHistoricalTargets(history,cutoff){
  const pairCounts=PAIRS.map(()=>new Float64Array(100));
  for(let row=0;row<cutoff;row++){
    const digits=history[row].digits;
    for(let k=0;k<PAIRS.length;k++){
      const [a,b]=PAIRS[k];
      pairCounts[k][digits[a]*10+digits[b]]+=1;
    }
  }
  return pairCounts.map(counts=>{
    const target=new Float64Array(100);
    for(let cell=0;cell<100;cell++)target[cell]=(counts[cell]+ALPHA/100)/(cutoff+ALPHA);
    return target;
  });
}
function sumAndNormalize(probabilities){
  let total=0;
  for(let i=0;i<probabilities.length;i++)total+=probabilities[i];
  verify(Number.isFinite(total)&&total>0,"independent probability normalization failed");
  for(let i=0;i<probabilities.length;i++)probabilities[i]/=total;
}
function deriveTwoWayDistribution(targets){
  const distribution=new Float64Array(STATE_COUNT);
  distribution.fill(1/STATE_COUNT);
  for(let pass=0;pass<SWEEPS;pass++){
    for(let constraint=0;constraint<PAIRS.length;constraint++){
      const current=new Float64Array(100);
      const cells=pairStates[constraint];
      for(let state=0;state<STATE_COUNT;state++)current[cells[state]]+=distribution[state];
      const factor=new Float64Array(100);
      for(let cell=0;cell<100;cell++){
        verify(current[cell]>0,"independent zero pair cell");
        factor[cell]=targets[constraint][cell]/current[cell];
      }
      for(let state=0;state<STATE_COUNT;state++)distribution[state]*=factor[cells[state]];
      sumAndNormalize(distribution);
    }
  }
  return distribution;
}
function scoreForecast(distribution,actual){
  const marginal=Array.from({length:5},()=>new Float64Array(10));
  for(let state=0;state<STATE_COUNT;state++){
    const mass=distribution[state];
    for(let p=0;p<5;p++)marginal[p][positionStates[p][state]]+=mass;
  }
  const actualIndex=Number(actual.number);
  const jointMass=distribution[actualIndex];
  let squareMass=0;
  for(let state=0;state<STATE_COUNT;state++)squareMass+=distribution[state]*distribution[state];
  const jointLL=Math.log(STATE_COUNT)+Math.log(Math.max(jointMass,EPS));
  const jointBrier=(1-1/STATE_COUNT)-(1-2*jointMass+squareMass);
  const positionLL=[],positionBrier=[];
  for(let p=0;p<5;p++){
    const observed=actual.digits[p],q=marginal[p];
    positionLL.push(Math.log(10)+Math.log(Math.max(q[observed],EPS)));
    let sumSquares=0;
    for(let digit=0;digit<10;digit++){
      const error=q[digit]-(digit===observed?1:0);
      sumSquares+=error*error;
    }
    positionBrier.push(.9-sumSquares);
  }
  return {positionLL,positionBrier,jointLL,jointBrier};
}
function maximumDifference(left,right,label){
  verify(Array.isArray(left)&&Array.isArray(right)&&left.length===right.length,label+" length mismatch");
  let max=0;
  for(let i=0;i<left.length;i++){
    if(Array.isArray(left[i])){
      verify(Array.isArray(right[i])&&left[i].length===right[i].length,label+" inner shape mismatch");
      for(let j=0;j<left[i].length;j++){
        const delta=Math.abs(left[i][j]-right[i][j]);
        if(!Number.isFinite(delta))throw new Error(label+" nonfinite comparison");
        if(delta>max)max=delta;
      }
    }else{
      const delta=Math.abs(left[i]-right[i]);
      if(!Number.isFinite(delta))throw new Error(label+" nonfinite comparison");
      if(delta>max)max=delta;
    }
  }
  return max;
}

const csvPath=process.argv[2]||"pl5_5digit.csv";
const reportPath=process.argv[3]||"research/ipf-evaluation-report.json";
const csvBytes=fs.readFileSync(csvPath);
const history=readDrawHistory(csvBytes.toString("utf8"));
const production=JSON.parse(fs.readFileSync(reportPath,"utf8"));
verify(production.protocol==="pl5-ipf-joint-v1","production report protocol mismatch");
const datasetHash=crypto.createHash("sha256").update(csvBytes).digest("hex");
verify(production.data?.sha256===datasetHash,"production report dataset SHA256 does not match independently parsed CSV");
verify(production.data?.rows===history.length,"production report row count does not match independently parsed CSV");
verify(production.rawForReproduction===undefined,"raw arrays must be nested in each evaluation block");
const blocks=production.evaluation?.blocks;
verify(Array.isArray(blocks)&&blocks.length===2,"production report must contain two blocks");
const first=history.length-2000, middle=first+1000;
verify(first>=100,"insufficient pre-test training history");
const expectedStarts=[first,middle], independentBlocks=[];
for(let block=0;block<2;block++){
  const start=expectedStarts[block],end=start+1000,prod=blocks[block];
  verify(prod.n===1000&&prod.startPeriod===history[start].period&&prod.endPeriod===history[end-1].period,
    "production block period mismatch for block "+(block+1));
  const reproduced={positionLogLossDifferences:Array.from({length:5},()=>[]),
    positionBrierDifferences:Array.from({length:5},()=>[]),jointLogLossDifferences:[],jointBrierDifferences:[]};
  for(let forecast=start;forecast<end;forecast++){
    // The training cutoff is strictly before the target draw.
    const targets=deriveHistoricalTargets(history,forecast);
    const distribution=deriveTwoWayDistribution(targets);
    const score=scoreForecast(distribution,history[forecast]);
    for(let p=0;p<5;p++){
      reproduced.positionLogLossDifferences[p].push(score.positionLL[p]);
      reproduced.positionBrierDifferences[p].push(score.positionBrier[p]);
    }
    reproduced.jointLogLossDifferences.push(score.jointLL);
    reproduced.jointBrierDifferences.push(score.jointBrier);
  }
  const raw=prod.rawForReproduction;
  verify(raw&&raw.positionLogLossDifferences&&raw.positionBrierDifferences&&
    raw.jointLogLossDifferences&&raw.jointBrierDifferences,
    "production report missing per-draw arrays; rerun patched locked evaluator");
  const checks={
    positionLogLoss:maximumDifference(reproduced.positionLogLossDifferences,raw.positionLogLossDifferences,"position Log-loss"),
    positionBrier:maximumDifference(reproduced.positionBrierDifferences,raw.positionBrierDifferences,"position Brier"),
    jointLogLoss:maximumDifference(reproduced.jointLogLossDifferences,raw.jointLogLossDifferences,"joint Log-loss"),
    jointBrier:maximumDifference(reproduced.jointBrierDifferences,raw.jointBrierDifferences,"joint Brier")
  };
  for(const [metric,error] of Object.entries(checks))verify(error<=TOL,"independent mismatch "+metric+" block "+(block+1)+": "+error);
  independentBlocks.push({block:block+1,firstPeriod:history[start].period,lastPeriod:history[end-1].period,
    forecasts:end-start,trainingUsesOnlyEarlierDraws:true,checks,passed:true});
}
const result={
  protocol:"pl5-locked-v1-independent-rolling-score-reproduction-v1",
  data:{rows:history.length,firstPeriod:history[0].period,lastPeriod:history.at(-1).period,
    sha256:datasetHash},
  model:{alpha:ALPHA,sweeps:SWEEPS,prior:"uniform joint",pairConstraints:PAIRS.length,
    targetFormula:"(pairCount + 30)/(trainingDraws + 3000)",normalization:"after every pair constraint update"},
  method:"Separate CSV parser, decimal-string state decoding, independent target counting, independent IPF updates, independent marginal scoring; compared every per-draw score array against the production locked-v1 report.",
  tolerance:TOL,blocks:independentBlocks,verifiedForecasts:independentBlocks.reduce((n,b)=>n+b.forecasts,0),
  scoreSeriesCompared:24,passed:independentBlocks.length===2&&independentBlocks.every(b=>b.passed),
  scope:"Complete independent reproduction of the 2,000 forecast score series and 24 metric arrays. This is not an elementwise comparison of all 100,000 joint probabilities for every forecast."
};
fs.writeFileSync("research/independent-rolling-score-reproduction.json",JSON.stringify(result,null,2)+"\n");
console.log(JSON.stringify(result,null,2));
