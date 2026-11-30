#!/usr/bin/env node
import fs from "node:fs";
import crypto from "node:crypto";
import {PureInteractionLogLinear} from "./pure-interaction-loglinear.mjs";
function assert(x,m){if(!x)throw new Error(m);}
function parse(s){
 const lines=s.trim().split(/\r?\n/);assert(lines[0]==="period,date,winningNumber","CSV header mismatch");
 const rows=lines.slice(1).map((l,i)=>{const p=l.split(",");assert(p.length===3&&/^\d{7}$/.test(p[0])&&/^\d{4}-\d{2}-\d{2}$/.test(p[1])&&/^\d{5}$/.test(p[2]),"bad row "+(i+2));return {period:p[0],date:p[1],number:p[2]};});
 for(let i=1;i<rows.length;i++)assert(rows[i].period>rows[i-1].period&&rows[i].date>rows[i-1].date,"chronology error");
 return rows;
}
function sha(b){return crypto.createHash("sha256").update(b).digest("hex");}
const file=process.argv[2]||"pl5_5digit.csv",bytes=fs.readFileSync(file),rows=parse(bytes.toString("utf8"));
assert(rows.length>=2200,"need warmup plus two 1,000-draw blocks");
const warmup=rows.length-2000,model=new PureInteractionLogLinear();
for(let i=0;i<warmup;i++)model.update(rows[i].number);
const blocks=[],all=[];
for(let b=0;b<2;b++){
 const start=warmup+b*1000,end=start+1000,improvements=[],brierImprovements=[],losses=[],diag=[];
 for(let t=start;t<end;t++){
  const scored=model.score(rows[t].number),uniformLog=Math.log(100000),uniformBrier=1-1/100000;
  improvements.push(uniformLog-scored.logLoss);brierImprovements.push(uniformBrier-scored.brier);losses.push(scored.logLoss);
  diag.push(scored.forecast.shrinkage);model.update(rows[t].number);
 }
 const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
 const result={block:b+1,startPeriod:rows[start].period,endPeriod:rows[end-1].period,n:1000,
  meanLogLossImprovementOverUniform:mean(improvements),meanBrierImprovementOverUniform:mean(brierImprovements),
  meanLogLoss:mean(losses),positiveLogLossDraws:improvements.filter(x=>x>0).length,
  shrinkageAtBlockEnd:diag.at(-1)};
 blocks.push(result);all.push(...improvements);
}
const report={protocol:"pl5-hierarchical-pure-interaction-loglinear-v1",
 provenance:{dataFile:file,dataSha256:sha(bytes),sourceSha256:sha(fs.readFileSync(new URL("./pure-interaction-loglinear.mjs",import.meta.url))),evaluatorSha256:sha(fs.readFileSync(new URL(import.meta.url))),node:process.version},
 data:{rows:rows.length,warmup,firstPeriod:rows[0].period,lastPeriod:rows.at(-1).period},
 model:{type:"hierarchical log-linear; each subset log-marginal is projected by centering on every included axis to isolate its pure interaction; orders 1-5; Dirichlet smoothing alpha/cell=30; order-specific shrinkage tau=[100,500,2500,12000,60000]",fullJointStates:100000,forecastRule:"strict prequential: score current draw before updating counts"},
 blocks,decision:{accepted:false,reason:"Exploratory retrospective evaluation only. The complete historical candidate registry, multiplicity-adjusted inferential test, independent full forecast reproduction and untouched prospective confirmation remain required."}};
fs.writeFileSync("research/pure-interaction-evaluation.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify({blocks,decision:report.decision,report:"research/pure-interaction-evaluation.json"},null,2));
