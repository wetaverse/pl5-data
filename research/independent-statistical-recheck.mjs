#!/usr/bin/env node
/**
 * Independent re-analysis of per-draw OOS score differences.
 * Uses a separately coded xorshift PRNG and 4,000 circular-block resamples,
 * then independently applies Holm correction to the same frozen 24-test family.
 * This validates score aggregation/inference, not forecast generation.
 */
import fs from "node:fs";
const B=4000, BLOCK=20, SEED=0x5A17C0DE;
function assert(ok,msg){if(!ok)throw new Error(msg);}
function random(seed){
  let x=seed>>>0;
  return ()=>{
    x^=x<<13;x^=x>>>17;x^=x<<5;
    return (x>>>0)/4294967296;
  };
}
function quantile(sorted,p){
  const x=p*(sorted.length-1),lo=Math.floor(x),hi=Math.ceil(x);
  return sorted[lo]+(sorted[hi]-sorted[lo])*(x-lo);
}
function independentlyBootstrap(values,seed){
  assert(Array.isArray(values)&&values.length===1000,"each raw OOS vector must contain exactly 1,000 draws");
  let mean=0;for(const x of values){assert(Number.isFinite(x),"non-finite per-draw score");mean+=x;}mean/=values.length;
  const rng=random(seed),boot=new Array(B),nullBoot=new Array(B);
  const centered=values.map(x=>x-mean);
  for(let b=0;b<B;b++){
    let sum=0,nullSum=0,n=0;
    while(n<values.length){
      const start=Math.floor(rng()*values.length),take=Math.min(BLOCK,values.length-n);
      for(let j=0;j<take;j++){
        const idx=(start+j)%values.length;
        sum+=values[idx];
        nullSum+=centered[idx];
      }
      n+=take;
    }
    boot[b]=sum/values.length;
    nullBoot[b]=nullSum/values.length;
  }
  const sorted=boot.slice().sort((a,b)=>a-b);
  let tail=0;for(const x of nullBoot)if(Math.abs(x)>=Math.abs(mean))tail++;
  return {mean,ci95:[quantile(sorted,.025),quantile(sorted,.975)],p:(tail+1)/(B+1),resamples:B,blockLength:BLOCK,pValueMethod:"two-sided centered circular moving-block bootstrap under zero-mean null"};
}
function holm(rows){
  const sorted=rows.map((x,i)=>({...x,idx:i})).sort((a,b)=>a.p-b.p);
  let previous=0;
  for(let i=0;i<sorted.length;i++){
    const adjusted=Math.min(1,(sorted.length-i)*sorted[i].p);
    previous=Math.max(previous,adjusted);sorted[i].holm_p=previous;
  }
  return sorted.sort((a,b)=>a.idx-b.idx).map(({idx,...x})=>x);
}
const source=JSON.parse(fs.readFileSync("research/higher-order-evaluation-report.json","utf8"));
const tests=[];
for(let bi=0;bi<source.evaluation.blocks.length;bi++){
  const block=source.evaluation.blocks[bi],prefix="block"+(bi+1)+"_";
  assert(block.n===1000,"block must contain 1,000 draws");
  for(const model of ["order2","order3","order4","order5","dynamic"]){
    for(const metric of ["log","brier"]){
      const r=independentlyBootstrap(block.rawDifferences[model][metric],SEED+bi*100+tests.length);
      tests.push({name:prefix+model+"_"+metric+"_vs_uniform",...r});
    }
  }
  for(const metric of ["log","brier"]){
    const r=independentlyBootstrap(block.rawDynamicVsBestSingle[metric],SEED+bi*100+tests.length);
    tests.push({name:prefix+"dynamic_"+metric+"_vs_prequential_best_single",...r});
  }
}
const corrected=holm(tests);
const uniformLog=Math.log(100000),logK=Math.log(5);
const independentlyCheckedRegret=source.evaluation.blocks.map(block=>{
  const dynamic=block.rawDifferences.dynamic.log.map(x=>uniformLog-x);
  const components=["order2","order3","order4","order5"].map(name=>block.rawDifferences[name].log.map(x=>uniformLog-x));
  const epochs=[];
  for(let from=0;from<dynamic.length;from+=200){
    const to=Math.min(dynamic.length,from+200);
    let mix=0;for(let i=from;i<to;i++)mix+=dynamic[i];
    const modelTotals=components.map(values=>{let sum=0;for(let i=from;i<to;i++)sum+=values[i];return sum;});
    modelTotals.push((to-from)*uniformLog);
    epochs.push({from,to,regret:mix-Math.min(...modelTotals)});
  }
  return {epochs,logKBound:logK,satisfied:epochs.every(x=>x.regret<=logK+1e-8)};
});
const result={
  protocol:"pl5-independent-statistical-recheck-v1",
  method:"separate implementation; xorshift32 RNG; 4,000 circular moving-block bootstrap resamples; block length 20; independent Holm implementation",
  inputProtocol:source.protocol,
  testCount:corrected.length,
  results:corrected,
  fixedShareRegret:independentlyCheckedRegret,
  gates:{
    complete24TestFamily:corrected.length===24,
    all24HolmAndCI:corrected.length===24&&corrected.every(x=>x.holm_p<.05&&x.ci95[0]>0),
    dynamicBeatsPastBestSingleBothBlocks:corrected.filter(x=>x.name.includes("vs_prequential_best_single")).length===4&&corrected.filter(x=>x.name.includes("vs_prequential_best_single")).every(x=>x.holm_p<.05&&x.ci95[0]>0),
    independentlyVerifiedFixedShareLogLossRegret:independentlyCheckedRegret.length===2&&independentlyCheckedRegret.every(x=>x.satisfied)
  },
  limitation:"This independently recomputes inference from frozen per-draw score differences. It does not independently regenerate all 100,000-state forecasts; a separate forecast-engine reproduction remains required."
};
fs.writeFileSync("research/independent-statistical-recheck.json",JSON.stringify(result,null,2)+"\n");
console.log(JSON.stringify({gates:result.gates,testCount:result.testCount,report:"research/independent-statistical-recheck.json"},null,2));
