// Deliberately separate reference implementation for full-vector reproduction.
export function independentPureInteractionForecast(outcomes,{alpha=30,tau=[0,100,500,2500,12000,60000]}={}){
  const n=outcomes.length;
  if(!n)throw new Error("reference requires observations");
  const digits=outcomes.map(v=>String(v).padStart(5,"0").split("").map(Number));
  if(digits.some(d=>d.length!==5||d.some(x=>!Number.isInteger(x)||x<0||x>9)))throw new Error("invalid outcome");
  const terms=[];
  for(let mask=1;mask<32;mask++){
    const pos=[];for(let p=0;p<5;p++)if(mask&(1<<p))pos.push(p);
    const k=pos.length,size=10**k,strides=pos.map((_,i)=>10**(k-i-1));
    const count=new Float64Array(size);
    for(const d of digits){let ix=0;for(const p of pos)ix=ix*10+d[p];count[ix]++;}
    const effect=new Float64Array(size);
    for(let ix=0;ix<size;ix++)effect[ix]=Math.log((count[ix]+alpha)/(n+alpha*size));
    // Center using independent bucket accumulation, rather than production's block traversal.
    for(let axis=0;axis<k;axis++){
      const stride=strides[axis],sum=new Float64Array(size),mean=new Float64Array(size);
      for(let ix=0;ix<size;ix++){
        const d=Math.floor(ix/stride)%10,bucket=ix-d*stride;
        sum[bucket]+=effect[ix];
      }
      for(let ix=0;ix<size;ix++)if(Math.floor(ix/stride)%10===0)mean[ix]=sum[ix]/10;
      for(let ix=0;ix<size;ix++){
        const d=Math.floor(ix/stride)%10,bucket=ix-d*stride;
        effect[ix]-=mean[bucket];
      }
    }
    terms.push({pos,k,strides,effect,shrink:n/(n+tau[k])});
  }
  const logp=new Float64Array(100000);
  for(let state=0;state<100000;state++){
    const d=[Math.floor(state/10000),Math.floor(state/1000)%10,Math.floor(state/100)%10,Math.floor(state/10)%10,state%10];
    for(const term of terms){
      let ix=0;for(const p of term.pos)ix=ix*10+d[p];
      logp[state]+=term.shrink*term.effect[ix];
    }
  }
  let peak=-Infinity;for(const x of logp)if(x>peak)peak=x;
  let z=0;for(const x of logp)z+=Math.exp(x-peak);
  const out=new Float64Array(100000);for(let i=0;i<out.length;i++)out[i]=Math.exp(logp[i]-peak)/z;
  return out;
}
