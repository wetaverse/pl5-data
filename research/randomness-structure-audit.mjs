#!/usr/bin/env node
/**
 * Randomness-structure audit, not a forecasting model.
 * Tests whether historical digit marginals, within-draw position pairs, or
 * same-position temporal lags depart from exchangeability. Permutations retain
 * observed digit counts, use deterministic seeds, and are Holm-adjusted.
 */
import fs from "node:fs";
import crypto from "node:crypto";

function assert(ok,msg){if(!ok)throw new Error(msg);}
function rng(seed){let x=seed>>>0;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296;};}
function shuffle(a,random){const out=Uint8Array.from(a);for(let i=out.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[out[i],out[j]]=[out[j],out[i]];}return out;}
function chiSquare(table,rows,cols){
  const r=new Float64Array(rows),c=new Float64Array(cols);let n=0;
  for(let i=0;i<rows;i++)for(let j=0;j<cols;j++){const v=table[i*cols+j];r[i]+=v;c[j]+=v;n+=v;}
  let stat=0;
  for(let i=0;i<rows;i++)for(let j=0;j<cols;j++){
    const expected=r[i]*c[j]/n;if(expected>0){const d=table[i*cols+j]-expected;stat+=d*d/expected;}
  }
  return stat;
}
function contingency(a,b,offset=0){
  const t=new Float64Array(100);let n=0;
  for(let i=0;i+offset<a.length;i++){t[a[i]*10+b[i+offset]]++;n++;}
  return {table:t,n,stat:chiSquare(t,10,10)};
}
function empiricalPermutationP(observed,buildStatistic,permutations,seed){
  const random=rng(seed);let exceed=0;
  for(let b=0;b<permutations;b++)if(buildStatistic(random)>=observed-1e-12)exceed++;
  return (exceed+1)/(permutations+1);
}
function holm(rows){
  const sorted=rows.map((x,i)=>({...x,index:i})).sort((a,b)=>a.p-b.p);
  let running=0,m=sorted.length;
  for(let i=0;i<m;i++){running=Math.max(running,(m-i)*sorted[i].p);sorted[i].holmP=Math.min(1,running);}
  const out=new Array(m);for(const x of sorted)out[x.index]=x;return out;
}
export function auditDigitSequence(digits,{permutations=999,seed=20261201}={}){
  if(!Array.isArray(digits)||digits.length<100)throw new Error("at least 100 draws are required");
  if(!Number.isInteger(permutations)||permutations<99)throw new Error("at least 99 permutations are required");
  if(digits.some(row=>!Array.isArray(row)||row.length!==5||row.some(d=>!Number.isInteger(d)||d<0||d>9)))throw new Error("each draw must contain five integer digits");
  const cols=Array.from({length:5},(_,p)=>Uint8Array.from(digits,row=>row[p]));
  const results=[];
  // 10 within-draw position-pair tests: permute one column to preserve both marginals.
  let testIndex=0;
  for(let a=0;a<5;a++)for(let b=a+1;b<5;b++){
    const base=contingency(cols[a],cols[b]);
    const p=empiricalPermutationP(base.stat,random=>contingency(cols[a],shuffle(cols[b],random)).stat,permutations,seed+ ++testIndex);
    results.push({family:"within_draw_pair",positions:[a+1,b+1],n:digits.length,statistic:base.stat,p});
  }
  // 10 temporal tests: same position at lag 1 and 2; shuffle order, retain marginals.
  for(let pos=0;pos<5;pos++)for(const lag of [1,2]){
    const base=contingency(cols[pos],cols[pos],lag);
    const p=empiricalPermutationP(base.stat,random=>{const perm=shuffle(cols[pos],random);return contingency(perm,perm,lag).stat;},permutations,seed+ ++testIndex);
    results.push({family:"temporal_lag",position:pos+1,lag,n:digits.length-lag,statistic:base.stat,p});
  }
  const adjusted=holm(results);
  const significant=adjusted.filter(x=>x.holmP<=0.05);
  return {
    method:"marginal-preserving permutation chi-square; Holm correction across 20 tests",
    draws:digits.length,permutations,seed,testCount:adjusted.length,
    significantAt005:significant.length,
    findings:adjusted.map(({family,positions,position,lag,n,statistic,p,holmP})=>({family,positions,position,lag,n,statistic,p,holmP})),
    interpretation:significant.length
      ?"Evidence of at least one departure from the tested exchangeability null; this is diagnostic evidence only, not proof of exploitable predictive edge."
      :"No tested dependence detected at the registered 0.05 family-wise threshold; this does not prove perfect randomness or rule out other structures."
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
    const bytes=fs.readFileSync(file);const rows=parseDrawCsv(bytes.toString("utf8"));
    const report=auditDigitSequence(rows);
    report.dataSha256=crypto.createHash("sha256").update(bytes).digest("hex");
    fs.writeFileSync("research/randomness-structure-audit.json",JSON.stringify(report,null,2)+"\n");
    console.log(JSON.stringify(report,null,2));
  }catch(e){console.error(e.message);process.exitCode=1;}
}
