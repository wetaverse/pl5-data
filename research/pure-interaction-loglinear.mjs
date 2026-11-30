/**
 * Hierarchical log-linear pure-interaction model for five ordered digits.
 * Each subset's log marginal is projected with a centering operator on every
 * included axis. This removes all lower-order components: the resulting term
 * has zero mean along each axis and is the pure interaction for that subset.
 * A sum of these orthogonal terms defines a normalized full-joint forecast.
 */
const K=5, STATES=100000, ALPHA=30;
const TAU=[0,100,500,2500,12000,60000];
function makeSubsets(){
  const out=[];
  for(let mask=1;mask<32;mask++){
    const pos=[];for(let i=0;i<K;i++)if(mask&(1<<i))pos.push(i);
    const k=pos.length,size=10**k,strides=pos.map((_,i)=>10**(k-1-i));
    const cells=new Uint32Array(STATES);
    for(let s=0;s<STATES;s++){
      let c=0;for(const p of pos)c=c*10+Math.floor(s/10**(4-p))%10;
      cells[s]=c;
    }
    out.push({positions:pos,order:k,size,strides,cells,counts:new Float64Array(size),effect:new Float64Array(size)});
  }
  return out;
}
function digitsOf(value){
  const s=Array.isArray(value)?value.join(""):String(value);
  if(!/^\d{5}$/.test(s))throw new Error("outcome must be five digits");
  return s.split("").map(Number);
}
function centerAllAxes(a,k,strides){
  for(let axis=0;axis<k;axis++){
    const stride=strides[axis],block=stride*10;
    for(let base=0;base<a.length;base+=block){
      for(let off=0;off<stride;off++){
        let mean=0;for(let d=0;d<10;d++)mean+=a[base+d*stride+off]/10;
        for(let d=0;d<10;d++)a[base+d*stride+off]-=mean;
      }
    }
  }
  return a;
}
export class PureInteractionLogLinear{
  constructor({alphaPerCell=ALPHA,tauByOrder=TAU}={}){
    if(!(alphaPerCell>0)||!Number.isFinite(alphaPerCell))throw new Error("alphaPerCell must be positive");
    if(!Array.isArray(tauByOrder)||tauByOrder.length!==6||tauByOrder.some(x=>!(x>=0)||!Number.isFinite(x)))throw new Error("tauByOrder must contain six nonnegative values");
    this.alpha=alphaPerCell;this.tau=tauByOrder.slice();this.n=0;this.specs=makeSubsets();
  }
  update(value){
    const d=digitsOf(value);
    for(const spec of this.specs){let c=0;for(const p of spec.positions)c=c*10+d[p];spec.counts[c]++;}
    this.n++;
  }
  fitEffects(){
    for(const s of this.specs){
      const den=this.n+this.alpha*s.size;
      for(let i=0;i<s.size;i++)s.effect[i]=Math.log((s.counts[i]+this.alpha)/den);
      centerAllAxes(s.effect,s.order,s.strides);
    }
  }
  forecast(){
    if(this.n<1)throw new Error("at least one training draw required");
    this.fitEffects();
    const logp=new Float64Array(STATES);
    for(const s of this.specs){
      const shrink=this.n/(this.n+this.tau[s.order]);
      if(shrink===0)continue;
      const cells=s.cells,e=s.effect;
      for(let state=0;state<STATES;state++)logp[state]+=shrink*e[cells[state]];
    }
    let max=-Infinity;for(const x of logp)if(x>max)max=x;
    let z=0;for(const x of logp)z+=Math.exp(x-max);
    if(!(z>0)||!Number.isFinite(z))throw new Error("invalid log-linear partition function");
    const probabilities=new Float64Array(STATES);
    let sum=0,squares=0;
    for(let i=0;i<STATES;i++){
      const p=Math.exp(logp[i]-max)/z;
      if(!Number.isFinite(p)||p<0)throw new Error("invalid joint probability");
      probabilities[i]=p;sum+=p;squares+=p*p;
    }
    if(Math.abs(sum-1)>1e-10)throw new Error("joint forecast normalization failed: "+sum);
    return {probabilities,sum,squares,orders:[1,2,3,4,5],pureInteraction:true,
      shrinkage:Object.fromEntries([1,2,3,4,5].map(k=>[k,this.n/(this.n+this.tau[k])]))};
  }
  score(value){
    const d=digitsOf(value),index=Number(d.join(""));
    const f=this.forecast(),p=f.probabilities[index];
    return {logLoss:-Math.log(p),brier:1-2*p+f.squares,actualProbability:p,forecast:f};
  }
  diagnostics(){
    const effects={};
    for(const s of this.specs){
      let maxAxisMean=0;
      for(let axis=0;axis<s.order;axis++){
        const stride=s.strides[axis],block=stride*10;
        for(let base=0;base<s.size;base+=block)for(let off=0;off<stride;off++){
          let mean=0;for(let d=0;d<10;d++)mean+=s.effect[base+d*stride+off]/10;
          maxAxisMean=Math.max(maxAxisMean,Math.abs(mean));
        }
      }
      effects[s.order]??={terms:0,maxZeroSumError:0};
      effects[s.order].terms++;effects[s.order].maxZeroSumError=Math.max(effects[s.order].maxZeroSumError,maxAxisMean);
    }
    return {observations:this.n,terms:effects};
  }
}
export {STATES as PURE_INTERACTION_STATES};
