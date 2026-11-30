/**
 * Advanced validation primitives for PL5 research.
 * Exploratory utilities only: no candidate is promoted without locked OOS tests.
 */
export const DIGITS = 5;
export const STATES = 100000;

export function normalizeProbability(input, tolerance = 1e-12) {
  if (!input || input.length !== STATES) throw new Error("joint vector must contain 100000 states");
  const p = Float64Array.from(input);
  let sum = 0, correction = 0;
  for (const x of p) {
    if (!Number.isFinite(x) || x < 0) throw new Error("probabilities must be finite and nonnegative");
    const y = x - correction, t = sum + y;
    correction = (t - sum) - y; sum = t;
  }
  if (!(sum > 0) || !Number.isFinite(sum)) throw new Error("joint distribution has zero or invalid mass");
  for (let i=0;i<p.length;i++) p[i] /= sum;
  let check = 0;
  for (const x of p) check += x;
  if (!Number.isFinite(check) || Math.abs(check-1)>tolerance) throw new Error("normalization failed tolerance");
  return p;
}

export function marginal(probability, positions) {
  if (!Array.isArray(positions) || !positions.length || positions.some(x=>!Number.isInteger(x)||x<0||x>=5) || new Set(positions).size!==positions.length) throw new Error("invalid marginal positions");
  const out = new Float64Array(10 ** positions.length);
  for (let s=0;s<STATES;s++) {
    let cell=0;
    for (const pos of positions) cell=cell*10+(Math.floor(s/10**(4-pos))%10);
    out[cell]+=probability[s];
  }
  return out;
}

// Deliberately independent reference implementation: decode each state as a
// zero-padded decimal string rather than sharing the production index formula.
export function referenceMarginal(probability, positions) {
  const out = new Float64Array(10 ** positions.length);
  for (let s=0;s<STATES;s++) {
    const digits=String(s).padStart(5,"0");
    const key=positions.map(pos=>digits[pos]).join("");
    out[Number(key)]+=probability[s];
  }
  return out;
}

export function equalMassCalibration(confidence, outcome, bins=10) {
  if (confidence.length!==outcome.length || !Number.isInteger(bins) || bins<2 || bins>confidence.length) throw new Error("invalid calibration inputs");
  const rows=confidence.map((c,i)=>{
    if(!Number.isFinite(c)||c<0||c>1) throw new Error("confidence outside [0,1]");
    return {c, y:outcome[i]?1:0, i};
  }).sort((a,b)=>a.c-b.c || a.i-b.i);
  let ece=0; const result=[];
  for(let b=0;b<bins;b++){
    const lo=Math.floor(b*rows.length/bins), hi=Math.floor((b+1)*rows.length/bins);
    let c=0,y=0;
    for(let i=lo;i<hi;i++){c+=rows[i].c;y+=rows[i].y;}
    const n=hi-lo, meanConfidence=c/n, frequency=y/n;
    ece+=n/rows.length*Math.abs(meanConfidence-frequency);
    result.push({n,meanConfidence,observedFrequency:frequency});
  }
  return {ece,bins:result};
}

// Rolling prequential loss weighting. A shrinkage term and temperature damp
// noisy short-window winners; a floor prevents accidental model extinction.
export function dynamicWeights(lossHistory, {window=200, minObservations=100, temperature=0.25, priorStrength=100, floor=0.02}={}) {
  const names=Object.keys(lossHistory);
  if(names.length<2 || !(window>0) || !(minObservations>0) || !(temperature>0) || !(priorStrength>=0) || !(floor>=0) || floor*names.length>=1) throw new Error("invalid dynamic-weight configuration");
  const lengths=names.map(n=>lossHistory[n].length);
  if(new Set(lengths).size!==1) throw new Error("model loss histories must align");
  const n=lengths[0], start=Math.max(0,n-window), count=n-start;
  if(count<minObservations) return Object.fromEntries(names.map(n=>[n,1/names.length]));
  const means=names.map(name=>{
    const a=lossHistory[name].slice(start);
    if(a.some(x=>!Number.isFinite(x)||x<0)) throw new Error("losses must be finite and nonnegative");
    const avg=a.reduce((s,x)=>s+x,0)/a.length;
    return (count*avg+priorStrength*names.reduce((s,k)=>s+lossHistory[k].slice(start).reduce((u,x)=>u+x,0)/count,0)/names.length)/(count+priorStrength);
  });
  const baseline=Math.min(...means), raw=means.map(x=>Math.exp(-(x-baseline)/temperature));
  const total=raw.reduce((a,b)=>a+b,0), weights=raw.map(x=>floor+(1-floor*names.length)*x/total);
  return Object.fromEntries(names.map((name,i)=>[name,weights[i]]));
}

// Chronological nested selection: every inner validation fold occurs after its
// own training prefix and before the outer test interval.
export function nestedChronologicalFolds(length, {outerTestSize=200, innerFolds=3, minTrain=500}={}) {
  if(!Number.isInteger(length)||!Number.isInteger(outerTestSize)||!Number.isInteger(innerFolds)||!Number.isInteger(minTrain)||outerTestSize<=0||innerFolds<2||minTrain<=0) throw new Error("invalid nested-fold configuration");
  const outerStart=length-outerTestSize;
  if(outerStart<minTrain+innerFolds) throw new Error("insufficient history for nested chronological validation");
  const width=Math.floor((outerStart-minTrain)/innerFolds), inner=[];
  for(let k=0;k<innerFolds;k++){
    const trainEnd=minTrain+k*width, validStart=trainEnd, validEnd=k===innerFolds-1?outerStart:minTrain+(k+1)*width;
    if(validEnd<=validStart) throw new Error("empty inner validation fold");
    inner.push({trainStart:0,trainEnd,validationStart:validStart,validationEnd:validEnd});
  }
  return {inner,outer:{trainStart:0,trainEnd:outerStart,testStart:outerStart,testEnd:length}};
}

export function fitHigherOrderIPF(constraints, {iterations=35, initial=null, tolerance=1e-12}={}) {
  if(!Array.isArray(constraints)||!constraints.length||!Number.isInteger(iterations)||iterations<1) throw new Error("invalid higher-order IPF configuration");
  const prepared=constraints.map(({positions,target})=>{
    if(!Array.isArray(positions)||positions.length<2||positions.length>5||new Set(positions).size!==positions.length||positions.some(x=>!Number.isInteger(x)||x<0||x>=5)) throw new Error("invalid interaction positions");
    const cells=10**positions.length;
    if(!target||target.length!==cells) throw new Error("interaction target has wrong dimension");
    const q=Float64Array.from(target);
    let sum=0;
    for(const x of q){if(!Number.isFinite(x)||x<=0)throw new Error("smoothed interaction targets must be positive and finite");sum+=x;}
    if(Math.abs(sum-1)>tolerance)throw new Error("interaction target must sum to one");
    return {positions,target:q};
  });
  let p=initial?normalizeProbability(initial):new Float64Array(STATES).fill(1/STATES);
  for(let it=0;it<iterations;it++) for(const {positions,target} of prepared){
    const current=new Float64Array(target.length), cells=new Uint32Array(STATES);
    for(let s=0;s<STATES;s++){
      let cell=0;
      for(const pos of positions)cell=cell*10+(Math.floor(s/10**(4-pos))%10);
      cells[s]=cell;current[cell]+=p[s];
    }
    const ratio=new Float64Array(target.length);
    for(let c=0;c<target.length;c++){
      if(!(current[c]>0)||!Number.isFinite(current[c]))throw new Error("zero or invalid current interaction marginal");
      ratio[c]=target[c]/current[c];
      if(!Number.isFinite(ratio[c])||ratio[c]<=0)throw new Error("invalid interaction scaling factor");
    }
    for(let s=0;s<STATES;s++)p[s]*=ratio[cells[s]];
    p=normalizeProbability(p);
  }
  const diagnostics=prepared.map(({positions,target})=>{
    const got=marginal(p,positions);
    let maxAbsoluteError=0;
    for(let i=0;i<target.length;i++)maxAbsoluteError=Math.max(maxAbsoluteError,Math.abs(got[i]-target[i]));
    return {positions,maxAbsoluteError};
  });
  return {probability:p,diagnostics,maxMarginalError:Math.max(...diagnostics.map(x=>x.maxAbsoluteError))};
}

export function blendJointModels(models, weights) {
  const names=Object.keys(models);
  if(names.length<2||names.some(n=>!Number.isFinite(weights[n])||weights[n]<0))throw new Error("invalid model blend weights");
  const sum=names.reduce((s,n)=>s+weights[n],0);
  if(Math.abs(sum-1)>1e-12)throw new Error("blend weights must sum to one");
  const out=new Float64Array(STATES);
  for(const name of names){
    const p=models[name];
    if(!p||p.length!==STATES)throw new Error("each model must provide 100000 joint probabilities");
    for(let i=0;i<STATES;i++){
      if(!Number.isFinite(p[i])||p[i]<0)throw new Error("invalid model probability");
      out[i]+=weights[name]*p[i];
    }
  }
  return normalizeProbability(out);
}

export function ablationSummary(fullModelLoss, ablatedLosses) {
  if(!Number.isFinite(fullModelLoss)||!ablatedLosses||!Object.keys(ablatedLosses).length)throw new Error("invalid ablation inputs");
  return Object.fromEntries(Object.entries(ablatedLosses).map(([module,loss])=>{
    if(!Number.isFinite(loss))throw new Error("ablation loss must be finite");
    return [module,{fullModelLoss,ablatedModelLoss:loss,contribution:loss-fullModelLoss,helps:loss>fullModelLoss}];
  }));
}

export function robustnessSummary(reference, scenarios) {
  if(!Number.isFinite(reference)||reference<0||!Array.isArray(scenarios)||!scenarios.length)throw new Error("invalid robustness inputs");
  const rows=scenarios.map(({name,loss})=>{
    if(typeof name!=="string"||!Number.isFinite(loss)||loss<0)throw new Error("invalid robustness scenario");
    return {name,loss,delta:loss-reference,relativeDelta:reference===0?null:(loss-reference)/reference};
  });
  return {referenceLoss:reference,scenarios:rows,worstAbsoluteDelta:Math.max(...rows.map(x=>Math.abs(x.delta)))};
}

export function selectByInnerValidation(candidates, folds, evaluate) {
  if(!Array.isArray(candidates)||!candidates.length||!Array.isArray(folds)||!folds.length||typeof evaluate!=="function")throw new Error("invalid nested selection inputs");
  const results=candidates.map(candidate=>{
    const losses=folds.map(fold=>{
      const value=evaluate(candidate,fold);
      if(!Number.isFinite(value)||value<0)throw new Error("validation loss must be finite and nonnegative");
      return value;
    });
    return {candidate,meanLoss:losses.reduce((a,b)=>a+b,0)/losses.length,foldLosses:losses};
  }).sort((a,b)=>a.meanLoss-b.meanLoss);
  return {selected:results[0].candidate,ranking:results};
}
