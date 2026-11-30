#!/usr/bin/env node
import fs from "node:fs";
import crypto from "node:crypto";
import { BayesianSubsetEnsemble } from "./bayesian-subset-ensemble.mjs";

function assert(ok, msg) { if (!ok) throw new Error(msg); }
function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/);
  assert(lines[0] === "period,date,winningNumber", "CSV header mismatch");
  const rows = lines.slice(1).map((line, i) => {
    const p = line.split(",");
    assert(p.length === 3 && /^\d{7}$/.test(p[0]) && /^\d{4}-\d{2}-\d{2}$/.test(p[1]) && /^\d{5}$/.test(p[2]), "invalid CSV row " + (i + 2));
    return { period: p[0], date: p[1], number: p[2] };
  });
  for (let i = 1; i < rows.length; i++) assert(rows[i].period > rows[i - 1].period && rows[i].date > rows[i - 1].date, "chronology failure");
  return rows;
}
function sha(file) { return crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex"); }
function quantile(values, q) { const x = values.slice().sort((a,b)=>a-b); return x[Math.floor(q * (x.length - 1))]; }
function blockBootstrap(values, seed=20261130, reps=2000, block=20) {
  const n = values.length, mean = values.reduce((a,b)=>a+b,0)/n;
  let state = seed >>> 0;
  const rand = () => { state = (Math.imul(state,1664525)+1013904223)>>>0; return state/4294967296; };
  const samples = [];
  for (let b=0;b<reps;b++) {
    let sum=0,k=0;
    while(k<n) { const start=Math.floor(rand()*n), take=Math.min(block,n-k); for(let j=0;j<take;j++) sum+=values[(start+j)%n]; k+=take; }
    samples.push(sum/n);
  }
  const centered=values.map(x=>x-mean);
  let tail=0;
  for(let b=0;b<reps;b++) {
    let sum=0,k=0;
    while(k<n) { const start=Math.floor(rand()*n), take=Math.min(block,n-k); for(let j=0;j<take;j++) sum+=centered[(start+j)%n]; k+=take; }
    if(Math.abs(sum/n)>=Math.abs(mean)) tail++;
  }
  return {mean, ci95:[quantile(samples,.025),quantile(samples,.975)], p:(tail+1)/(reps+1), reps, blockLength:block};
}
const file = process.argv[2] || "pl5_5digit.csv";
const bytes = fs.readFileSync(file), rows = parseCSV(bytes.toString("utf8"));
assert(rows.length > 500, "need >500 rows for warmup and prequential evaluation");
const warmup = Math.min(500, Math.floor(rows.length/3));
const model = new BayesianSubsetEnsemble();
for (let i=0;i<warmup;i++) model.update(rows[i].number);
const improvements=[];
let exactProbability=0;
for (let i=warmup;i<rows.length;i++) {
  const before = model.probabilities(rows[i].number);
  const loss = -Math.log(before);
  improvements.push(Math.log(100000)-loss);
  exactProbability += before;
  model.update(rows[i].number);
}
const mean = improvements.reduce((a,b)=>a+b,0)/improvements.length;
const report = {
  protocol:"pl5-bayesian-subset-mixture-v1",
  status:"exploratory_not_accepted",
  provenance:{dataFile:file,dataSha256:crypto.createHash("sha256").update(bytes).digest("hex"),evaluatorSha256:sha(new URL(import.meta.url).pathname),node:process.version},
  data:{rows:rows.length,firstPeriod:rows[0].period,lastPeriod:rows.at(-1).period,warmup,scored:improvements.length,scoreStart:rows[warmup].period,scoreEnd:rows.at(-1).period},
  model:{type:"sequential Bayesian model averaging over 31 Dirichlet subset experts plus a uniform full-joint expert",alphaPerCell:30,uniformPrior:.5,orders:[1,2,3,4,5],scope:"subset dependence experts; not isolated pure interaction effects"},
  metrics:{meanLogLossImprovementOverUniform:mean,meanObservedOutcomeProbability:exactProbability/improvements.length,bootstrap:blockBootstrap(improvements),finalPosterior:model.snapshot()},
  decision:{accepted:false,reason:"Exploratory full-history prequential result. Candidate-family search correction, independent forecast-engine reproduction, untouched prospective confirmation, and pure-interaction decomposition are not yet complete."}
};
fs.writeFileSync("research/bayesian-subset-evaluation.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify({data:report.data,metrics:{meanLogLossImprovementOverUniform:mean,bootstrap:report.metrics.bootstrap},decision:report.decision,report:"research/bayesian-subset-evaluation.json"},null,2));
