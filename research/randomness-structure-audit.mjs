#!/usr/bin/env node
/**
 * 65-test randomness/dependence diagnostic; not a forecasting model.
 * Five marginal-uniformity tests, ten within-draw pair tests, and fifty
 * ordered cross-position lag tests (5x5 positions at lags 1 and 2).
 * All tests use deterministic Monte Carlo/permutation p-values and one
 * family-wise Holm correction. Detection is diagnostic, never proof of edge.
 */
import fs from "node:fs";
import crypto from "node:crypto";

function assert(ok,msg){if(!ok)throw new Error(msg);}
function rng(seed){let x=seed>>>0;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296;};}
function shuffle(a,random){const out=Uint8Array.from(a);for(let i=out.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[out[i],out[j]]=[out[j],out[i]];}return out;}
function chiSquare(table,rows,cols){
 const r=new Float64Array(rows),c=new Float64Array(cols);let n=0;
 for(let i=0;i<rows;i++)for(let j=0;j<cols;j++){const v=table[i*cols+j];r[i]+=v;c[j]+=v;n+=v;}
 let stat=0;for(let i=0;i<rows;i++)for(let j=0;j<cols;j++){const e=r[i]*c[j]/n;if(e>0){const d=table[i*cols+j]-e;stat+=d*d/e;}}
 return stat;
}
function contingency(a,b,lag=0){
 const t=new Float64Array(100);let n=0;
 for(let i=0;i+lag<a.length;i++){t[a[i]*10+b[i+lag]]++;n++;}
 return {stat:chiSquare(t,10,10),n};
}
function marginalStatistic(a){
 const counts=new Float64Array(10);for(const x of a)counts[x]++;
 const expected=a.length/10;let stat=0;for(const n of counts){const d=n-expected;stat+=d*d/expected;}return stat;
}
function empiricalP(observed,statistic,permutations,seed){
 const random=rng(seed);let exceed=0;
 for(let b=0;b<permutations;b++)if(statistic(random)>=observed-1e-12)exceed++;
 return(exceed+1)/(permutations+1);
}
function holm(rows){
 const sorted=rows.map((x,i)=>({...x,index:i})).sort((a,b)=>a.p-b.p||a.index-b.index);
 let running=0;for(let i=0;i<sorted.length;i++){running=Math.max(running,(sorted.length-i)*sorted[i].p);sorted[i].holmP=Math.min(1,running);}
 const out=new Array(sorted.length);for(const x of sorted)out[x.index]=x;return out;
}
export function auditDigitSequence(digits,{permutations=1999,seed=20261201}={}){
 if(!Array.isArray(digits)||digits.length<100)throw new Error("at least 100 draws are required");
 if(!Number.isInteger(permutations)||permutations<1999)throw new Error("at least 1999 permutations are required for the 65-test Holm family");
 if(digits.some(row=>!Array.isArray(row)||row.length!==5||row.some(d=>!Number.isInteger(d)||d<0||d>9)))throw new Error("each draw must contain five integer digits");
 const cols=Array.from({length:5},(_,p)=>Uint8Array.from(digits,row=>row[p]));
 const results=[];let testIndex=0;
 // 5 marginal uniformity tests. Monte Carlo null is i.i.d. Uniform{0,...,9}.
 for(let pos=0;pos<5;pos++){
  const observed=marginalStatistic(cols[pos]);
  const p=empiricalP(observed,random=>{
   const counts=new Float64Array(10);for(let i=0;i<digits.length;i++)counts[Math.floor(random()*10)]++;
   const expected=digits.length/10;let stat=0;for(const n of counts){const d=n-expected;stat+=d*d/expected;}return stat;
  },permutations,seed+ ++testIndex);
  results.push({family:"marginal_uniformity",position:pos+1,n:digits.length,statistic:observed,p});
 }
 // 10 within-draw position pairs; permuting one column preserves both marginals.
 for(let a=0;a<5;a++)for(let b=a+1;b<5;b++){
  const base=contingency(cols[a],cols[b]);
  const p=empiricalP(base.stat,random=>contingency(cols[a],shuffle(cols[b],random)).stat,permutations,seed+ ++testIndex);
  results.push({family:"within_draw_pair",positions:[a+1,b+1],n:base.n,statistic:base.stat,p});
 }
 // 50 ordered cross-position temporal tests: source[a,t] vs target[b,t+lag].
 // Target permutations retain the target marginal while destroying time alignment.
 for(let a=0;a<5;a++)for(let b=0;b<5;b++)for(const lag of [1,2]){
  const base=contingency(cols[a],cols[b],lag);
  const p=empiricalP(base.stat,random=>contingency(cols[a],shuffle(cols[b],random),lag).stat,permutations,seed+ ++testIndex);
  results.push({family:"cross_position_lag",sourcePosition:a+1,targetPosition:b+1,lag,n:base.n,statistic:base.stat,p});
 }
 assert(results.length===65,"registered test family must contain exactly 65 tests");
 const adjusted=holm(results),significant=adjusted.filter(x=>x.holmP<=0.05);
 return {
  method:"5 marginal-uniformity Monte Carlo tests + 10 within-draw pair permutation tests + 50 ordered cross-position lag permutation tests; one Holm correction across 65 tests",
  draws:digits.length,permutations,seed,testCount:adjusted.length,significantAt005:significant.length,
  familyCounts:{marginalUniformity:5,withinDrawPairs:10,crossPositionLags:50},
  findings:adjusted.map(({family,position,positions,sourcePosition,targetPosition,lag,n,statistic,p,holmP})=>({family,position,positions,sourcePosition,targetPosition,lag,n,statistic,p,holmP})),
  interpretation:significant.length
   ?"Evidence of at least one departure from the registered nulls; diagnostic only and not proof of exploitable predictive value."
   :"No tested departure detected at the registered 0.05 family-wise threshold; this does not prove perfect randomness or rule out untested structures."
 };
}
export function parseDrawCsv(text){
 const lines=text.replace(/^\uFEFF/,"").trim().split(/\r?\n/);
 if(lines[0]!=="period,date,winningNumber")throw new Error("CSV header mismatch");
 const digits=[],seen=new Set();let prev=null,prevDate=null;
 for(let i=1;i<lines.length;i++){
  const fields=lines[i].split(",");
  if(fields.length!==3||!/^\d{7}$/.test(fields[0])||!/^\d{4}-\d{2}-\d{2}$/.test(fields[1])||!/^\d{5}$/.test(fields[2]))throw new Error("invalid CSV row "+(i+1));
  const date=new Date(fields[1]+"T00:00:00.000Z");
  if(!Number.isFinite(date.getTime())||date.toISOString().slice(0,10)!==fields[1])throw new Error("invalid date at row "+(i+1));
  if(seen.has(fields[0])||(prev!==null&&fields[0]<=prev))throw new Error("periods must be unique and increasing");
  if(prev!==null){const py=Number(prev.slice(0,4)),pn=Number(prev.slice(4)),cy=Number(fields[0].slice(0,4)),cn=Number(fields[0].slice(4));if(!((cy===py&&cn===pn+1)||(cy===py+1&&cn===1)))throw new Error("period sequence discontinuity "+prev+" -> "+fields[0]);}
  if(prevDate!==null&&fields[1]<=prevDate)throw new Error("draw dates must be strictly increasing");
  seen.add(fields[0]);prev=fields[0];prevDate=fields[1];digits.push(fields[2].split("").map(Number));
 }
 return digits;
}
if(process.argv[1]&&import.meta.url===new URL("file://"+process.argv[1]).href){
 const file=process.argv[2]||"pl5_5digit.csv";
 try{
  const bytes=fs.readFileSync(file),rows=parseDrawCsv(bytes.toString("utf8")),report=auditDigitSequence(rows);
  report.dataSha256=crypto.createHash("sha256").update(bytes).digest("hex");
  fs.writeFileSync("research/randomness-structure-audit.json",JSON.stringify(report,null,2)+"\n");
  console.log(JSON.stringify(report,null,2));
 }catch(e){console.error(e.message);process.exitCode=1;}
}
