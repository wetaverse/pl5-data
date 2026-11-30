#!/usr/bin/env node
/**
 * Prequential positional transition benchmark.
 * Compares unconditional, lag-1, lag-2 digit models and a causal
 * per-position selector. Joint forecasts are products of five marginals.
 */
import fs from "node:fs";
const STATES=100000, PRIOR=30, WINDOW=200, MIN_HISTORY=100, BOOT=4000, BLOCK=20, SEED=20261130;
function assert(x,m){if(!x)throw new Error(m);}
function load(file){
 const lines=fs.readFileSync(file,"utf8").trim().split(/\r?\n/);
 assert(lines[0]==="period,date,winningNumber","bad CSV header");
 const rows=lines.slice(1).map((line,i)=>{const p=line.split(",");assert(p.length===3&&/^\d{7}$/.test(p[0])&&/^\d{5}$/.test(p[2]),"bad row "+(i+2));return {period:p[0],digits:p[2].split("").map(Number)};});
 for(let i=1;i<rows.length;i++){const a=+rows[i-1].period,b=+rows[i].period;assert(b===a+1||(Math.floor(b/1000)===Math.floor(a/1000)+1&&b%1000===1),"period gap");}
 return rows;
}
function distributions(rows,t,pos){
 const global=new Float64Array(10);for(let i=0;i<t;i++)global[rows[i].digits[pos]]++;
 const g=new Float64Array(10);for(let d=0;d<10;d++)g[d]=(global[d]+PRIOR)/(t+10*PRIOR);
 const c1=Array.from({length:10},()=>new Float64Array(10));
 const c2=Array.from({length:100},()=>new Float64Array(10));
 for(let i=1;i<t;i++){const a=rows[i-1].digits[pos],y=rows[i].digits[pos];c1[a][y]++;}\n for(let i=2;i<t;i++){const a=rows[i-1].digits[pos],b=rows[i-2].digits[pos],y=rows[i].digits[pos];c2[b*10+a][y]++;}
 const lag1=new Float64Array(10),lag2=new Float64Array(10);
 const prev=rows[t-1].digits[pos],prev2=rows[t-2].digits[pos];
 const d1=c1[prev],d2=c2[prev2*10+prev];
 const n1=d1.reduce((a,b)=>a+b,0),n2=d2.reduce((a,b)=>a+b,0);
 for(let d=0;d<10;d++){lag1[d]=(d1[d]+PRIOR)/(n1+10*PRIOR);lag2[d]=(d2[d]+PRIOR)/(n2+10*PRIOR);}
 return {global:g,lag1,lag2};
}
function oneScore(q,y){let ll=-Math.log(q[y]),bs=0;for(let d=0;d<10;d++){const e=q[d]-(d===y?1:0);bs+=e*e;}return {log:Math.log(10)-ll,brier:.9-bs};}
function jointScore(qs,digits){let actual=1,squares=1;for(let p=0;p<5;p++){actual*=qs[p][digits[p]];let s=0;for(const x of qs[p])s+=x*x;squares*=s;}return {log:Math.log(STATES)+Math.log(actual),brier:(1-1/STATES)-(1-2*actual+squares)};}
function rng(seed){return()=>{let t=seed+=0x6D2B79F5;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296;};}
function bootstrap(a,seed){const n=a.length,r=rng(seed),v=new Float64Array(BOOT);let mean=0;for(const x of a)mean+=x;mean/=n;for(let b=0;b<BOOT;b++){let s=0,k=0;while(k<n){const st=Math.floor(r()*n),len=Math.min(BLOCK,n-k);for(let j=0;j<len;j++)s+=a[(st+j)%n];k+=len;}v[b]=s/n;}const z=Array.from(v).sort((x,y)=>x-y);let extreme=0;for(const x of v)if(Math.abs(x-mean)>=Math.abs(mean))extreme++;return {mean,ci95:[z[Math.floor(.025*(BOOT-1))],z[Math.floor(.975*(BOOT-1))]],p:(extreme+1)/(BOOT+1)};}
function holm(a){const s=a.map((x,i)=>({...x,i})).sort((x,y)=>x.p-y.p);let prev=0;for(let i=0;i<s.length;i++){prev=Math.max(prev,Math.min(1,(s.length-i)*s[i].p));s[i].holm_p=prev;}return s.sort((x,y)=>x.i-y.i).map(({i,...x})=>x);}
const rows=load(process.argv[2]||"pl5_5digit.csv");assert(rows.length>=2202,"need 2-step warmup plus 2,000 test draws");
const first=rows.length-2000,mid=first+1000,blocks=[[first,mid],[mid,rows.length]],names=["global","lag1","lag2","adaptive"],results=[],tests=[];
for(let bi=0;bi<2;bi++){
 const [start,end]=blocks[bi],lossHistory=Array.from({length:5},()=>({global:[],lag1:[],lag2:[]})),diffs=Object.fromEntries(names.map(n=>[n,{log:[],brier:[]}]));
 const selectedCounts=Array.from({length:5},()=>({global:0,lag1:0,lag2:0}));
 for(let t=start;t<end;t++){
  const qs=Array.from({length:5},(_,p)=>distributions(rows,t,p)),actual=rows[t].digits;
  const picks=qs.map((q,p)=>{
   const h=lossHistory[p],n=h.global.length;if(n<MIN_HISTORY)return "global";
   const from=Math.max(0,n-WINDOW);let best="global",bestLoss=Infinity;
   for(const name of ["global","lag1","lag2"]){const v=h[name].slice(from);const m=v.reduce((a,b)=>a+b,0)/v.length;if(m<bestLoss){bestLoss=m;best=name;}}
   return best;
  });
  const selected=qs.map((q,p)=>q[picks[p]]);picks.forEach((x,p)=>selectedCounts[p][x]++);
  for(const name of ["global","lag1","lag2","adaptive"]){
   const q=name==="adaptive"?selected:qs.map(x=>x[name]);
   const s=jointScore(q,actual);diffs[name].log.push(s.log);diffs[name].brier.push(s.brier);
  }
  for(let p=0;p<5;p++)for(const name of ["global","lag1","lag2"]){const s=oneScore(qs[p][name],actual[p]);lossHistory[p][name].push(-Math.log(qs[p][name][actual[p]]));}
 }
 for(const name of names)for(const metric of ["log","brier"]){const r=bootstrap(diffs[name][metric],SEED+bi*100+tests.length);tests.push({name:"block"+(bi+1)+"_"+name+"_joint_"+metric+"_vs_uniform",...r,ciLowerAboveZero:r.ci95[0]>0});}
 results.push({startPeriod:rows[start].period,endPeriod:rows[end-1].period,n:end-start,meanImprovements:Object.fromEntries(names.map(n=>[n,{log:diffs[n].log.reduce((a,b)=>a+b,0)/1000,brier:diffs[n].brier.reduce((a,b)=>a+b,0)/1000}])),adaptiveSelectionCounts:selectedCounts});
}
const adjusted=holm(tests),report={protocol:"pl5-positional-transition-prequential-v1",data:{rows:rows.length,firstPeriod:rows[0].period,lastPeriod:rows.at(-1).period},priorPerConditionalCell:PRIOR,selector:{method:"per-position trailing-200 OOS log-loss selection among global, lag-1 and lag-2; minimum 100 prior forecasts; fallback global; current outcome appended after scoring"},blocks:results,tests:adjusted,multipleTesting:{method:"Holm across 16 joint product-model tests (four experts x two scores x two blocks)",count:adjusted.length},gates:{all16Pass:adjusted.length===16&&adjusted.every(x=>x.holm_p<.05&&x.ciLowerAboveZero),adaptiveBeatsUniformBothBlocks:adjusted.filter(x=>x.name.includes("adaptive_joint")).length===4&&adjusted.filter(x=>x.name.includes("adaptive_joint")).every(x=>x.holm_p<.05&&x.ciLowerAboveZero)}};
fs.writeFileSync("research/positional-transition-evaluation-report.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify({blocks:results,gates:report.gates,report:"research/positional-transition-evaluation-report.json"},null,2));
