#!/usr/bin/env node
/**
 * Position-marginal benchmark, strictly prequential.
 * Independent of the high-order IPF engine: estimates each of five digit
 * positions separately and evaluates the induced product joint distribution.
 */
import fs from "node:fs";
const STATES=100000, PRIOR_PER_DIGIT=30, BOOTSTRAPS=4000, BLOCK=20, SEED=20261130;
function assert(x,m){if(!x)throw new Error(m);}
function readRows(file){
 const lines=fs.readFileSync(file,"utf8").trim().split(/\r?\n/);
 assert(lines[0]==="period,date,winningNumber","bad CSV header");
 const rows=lines.slice(1).map((line,i)=>{
  const p=line.split(",");
  assert(p.length===3&&/^\d{7}$/.test(p[0])&&/^\d{5}$/.test(p[2]),"bad row "+(i+2));
  return {period:p[0],digits:p[2].split("").map(Number)};
 });
 for(let i=1;i<rows.length;i++){
  const a=+rows[i-1].period,b=+rows[i].period;
  assert(b===a+1||(Math.floor(b/1000)===Math.floor(a/1000)+1&&b%1000===1),"period gap");
 }
 return rows;
}
function forecast(rows,end){
 const q=[];
 for(let pos=0;pos<5;pos++){
  const c=new Float64Array(10);
  for(let t=0;t<end;t++)c[rows[t].digits[pos]]++;
  const den=end+10*PRIOR_PER_DIGIT,v=new Float64Array(10);
  for(let d=0;d<10;d++)v[d]=(c[d]+PRIOR_PER_DIGIT)/den;
  q.push(v);
 }
 return q;
}
function score(q,digits){
 let log=0,brier=0,productActual=1,productSquares=1;
 const per=[];
 for(let pos=0;pos<5;pos++){
  const p=q[pos],y=digits[pos];let sq=0,bs=0;
  for(let d=0;d<10;d++){sq+=p[d]*p[d];const e=p[d]-(d===y?1:0);bs+=e*e;}
  const ll=-Math.log(p[y]);log+=ll;brier+=bs;
  productActual*=p[y];productSquares*=sq;
  per.push({log:Math.log(10)-ll,brier:.9-bs});
 }
 const jointLog=Math.log(STATES)+Math.log(productActual);
 const jointBrier=(1-1/STATES)-(1-2*productActual+productSquares);
 return {per,jointLog,jointBrier};
}
function rng(seed){return()=>{let t=seed+=0x6D2B79F5;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296;};}
function boot(a,seed){
 const n=a.length,r=rng(seed),v=new Float64Array(BOOTSTRAPS);let mean=0;
 for(const x of a)mean+=x;mean/=n;
 for(let b=0;b<BOOTSTRAPS;b++){let s=0,k=0;while(k<n){const st=Math.floor(r()*n),len=Math.min(BLOCK,n-k);for(let j=0;j<len;j++)s+=a[(st+j)%n];k+=len;}v[b]=s/n;}
 const z=Array.from(v).sort((x,y)=>x-y);let e=0;for(const x of v)if(Math.abs(x-mean)>=Math.abs(mean))e++;
 return {mean,ci95:[z[Math.floor(.025*(BOOTSTRAPS-1))],z[Math.floor(.975*(BOOTSTRAPS-1))]],p:(e+1)/(BOOTSTRAPS+1)};
}
function holm(ts){const s=ts.map((x,i)=>({...x,i})).sort((a,b)=>a.p-b.p);let prev=0;for(let i=0;i<s.length;i++){prev=Math.max(prev,Math.min(1,(s.length-i)*s[i].p));s[i].holm_p=prev;}return s.sort((a,b)=>a.i-b.i).map(({i,...x})=>x);}
const rows=readRows(process.argv[2]||"pl5_5digit.csv");
assert(rows.length>=2200,"need warmup plus 2,000 test draws");
const first=rows.length-2000,mid=first+1000;
const blocks=[[first,mid],[mid,rows.length]],tests=[],summaries=[];
for(let bi=0;bi<2;bi++){
 const [start,end]=blocks[bi],diffs=Array.from({length:5},()=>({log:[],brier:[]})),joint={log:[],brier:[]};
 for(let t=start;t<end;t++){
  const q=forecast(rows,t),s=score(q,rows[t].digits);
  for(let p=0;p<5;p++){diffs[p].log.push(s.per[p].log);diffs[p].brier.push(s.per[p].brier);}
  joint.log.push(s.jointLog);joint.brier.push(s.jointBrier);
 }
 for(let p=0;p<5;p++)for(const metric of ["log","brier"]){const x=boot(diffs[p][metric],SEED+bi*100+p*2+(metric==="brier"?1:0));tests.push({name:"block"+(bi+1)+"_position"+(p+1)+"_"+metric+"_vs_uniform",...x,ciLowerAboveZero:x.ci95[0]>0});}
 for(const metric of ["log","brier"]){const x=boot(joint[metric],SEED+bi*100+20+(metric==="brier"?1:0));tests.push({name:"block"+(bi+1)+"_independent_product_joint_"+metric+"_vs_uniform",...x,ciLowerAboveZero:x.ci95[0]>0});}
 summaries.push({startPeriod:rows[start].period,endPeriod:rows[end-1].period,n:end-start,positionMeanImprovements:diffs.map((d,i)=>({position:i+1,log:d.log.reduce((a,b)=>a+b,0)/d.log.length,brier:d.brier.reduce((a,b)=>a+b,0)/d.brier.length})),independentProductJoint:{log:joint.log.reduce((a,b)=>a+b,0)/joint.log.length,brier:joint.brier.reduce((a,b)=>a+b,0)/joint.brier.length}});
}
const adjusted=holm(tests);
const report={protocol:"pl5-independent-position-marginal-prequential-v1",data:{rows:rows.length,firstPeriod:rows[0].period,lastPeriod:rows.at(-1).period},priorPerDigit:PRIOR_PER_DIGIT,blocks:summaries,tests:adjusted,multipleTesting:{method:"Holm across 24 tests; five positions and product-joint log-loss/Brier in both blocks",count:adjusted.length},gates:{all24HolmAndCI:adjusted.length===24&&adjusted.every(x=>x.holm_p<.05&&x.ciLowerAboveZero),bothBlocksProductJointPass:adjusted.filter(x=>x.name.includes("independent_product_joint")).length===4&&adjusted.filter(x=>x.name.includes("independent_product_joint")).every(x=>x.holm_p<.05&&x.ciLowerAboveZero)}};
fs.writeFileSync("research/position-marginal-evaluation-report.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify({summaries,gates:report.gates,report:"research/position-marginal-evaluation-report.json"},null,2));
