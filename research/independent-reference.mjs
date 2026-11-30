/**
 * Independent, deliberately simple reference implementation.
 * Uses decimal-string state decoding and direct nested loops; does not import
 * production indexing, marginal, normalization, or IPF helpers.
 */
const N=100000;
function decode(s){return String(s).padStart(5,"0");}
export function referenceNormalize(input){
  if(!input||input.length!==N)throw new Error("reference vector length mismatch");
  const out=Array.from(input);let sum=0;
  for(const x of out){if(!Number.isFinite(x)||x<0)throw new Error("invalid reference mass");sum+=x;}
  if(!(sum>0)||!Number.isFinite(sum))throw new Error("invalid reference total");
  for(let i=0;i<N;i++)out[i]/=sum;
  return out;
}
export function referenceJointMarginal(p,positions){
  const out=Array(10**positions.length).fill(0);
  for(let s=0;s<N;s++){
    const d=decode(s),key=positions.map(i=>d[i]).join("");
    out[Number(key)]+=p[s];
  }
  return out;
}
export function referenceFitIPF(constraints,{iterations=1,initial=null}={}){
  if(!Array.isArray(constraints)||!constraints.length||!Number.isInteger(iterations)||iterations<1)throw new Error("invalid reference IPF input");
  const specs=constraints.map(({positions,target})=>{
    if(!Array.isArray(positions)||positions.length<2||positions.length>5||new Set(positions).size!==positions.length||positions.some(i=>!Number.isInteger(i)||i<0||i>4))throw new Error("invalid reference positions");
    if(!target||target.length!==10**positions.length)throw new Error("invalid reference target shape");
    const q=Array.from(target);let z=0;for(const x of q){if(!Number.isFinite(x)||x<=0)throw new Error("invalid reference target value");z+=x;}
    if(Math.abs(z-1)>1e-10)throw new Error("reference target not normalized");
    return {positions,target:q};
  });
  let p=initial?referenceNormalize(initial):Array(N).fill(1/N);
  for(let sweep=0;sweep<iterations;sweep++)for(const {positions,target} of specs){
    const current=Array(target.length).fill(0),keys=Array(N);
    for(let s=0;s<N;s++){
      const d=decode(s),key=Number(positions.map(i=>d[i]).join(""));
      keys[s]=key;current[key]+=p[s];
    }
    const ratio=target.map((v,i)=>{
      if(!(current[i]>0))throw new Error("zero reference marginal cell");
      return v/current[i];
    });
    for(let s=0;s<N;s++)p[s]*=ratio[keys[s]];
    // Independent straightforward summation, retained for cross-check.
    let total=0;for(const x of p)total+=x;
    for(let s=0;s<N;s++)p[s]/=total;
  }
  return p;
}
