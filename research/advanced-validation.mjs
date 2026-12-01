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
  let check = 0, checkCorrection = 0;
  for (const x of p) {
    const y = x - checkCorrection, t = check + y;
    checkCorrection = (t - check) - y; check = t;
  }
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
    if(!(typeof outcome[i]==="boolean" || outcome[i]===0 || outcome[i]===1)) throw new Error("outcomes must be boolean or binary 0/1");
    return {c, y:(outcome[i]===true || outcome[i]===1)?1:0, i};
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
  if(names.length<2 || !Number.isInteger(window) || window<1 || !Number.isInteger(minObservations) || minObservations<1 || !(temperature>0) || !Number.isFinite(temperature) || !(priorStrength>=0) || !Number.isFinite(priorStrength) || !(floor>=0) || !Number.isFinite(floor) || floor*names.length>=1) throw new Error("invalid dynamic-weight configuration");
  const lengths=names.map(n=>lossHistory[n].length);
  if(names.some(name=>lossHistory[name].some(x=>!Number.isFinite(x)||x<0))) throw new Error("losses must be finite and nonnegative");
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

/**
 * Build a symmetric-Dirichlet-smoothed empirical target for any 2- to 5-way
 * ordered-position interaction. Exploratory candidate generator only.
 */
export function smoothedInteractionTarget(digitRows, positions, alpha=3000) {
  if(!Array.isArray(digitRows)||!digitRows.length)throw new Error("nonempty digit history required");
  if(!Array.isArray(positions)||positions.length<2||positions.length>5||new Set(positions).size!==positions.length||positions.some(x=>!Number.isInteger(x)||x<0||x>=5))throw new Error("invalid interaction positions");
  if(!Number.isFinite(alpha)||alpha<=0)throw new Error("alpha must be positive and finite");
  const cells=10**positions.length,counts=new Float64Array(cells);
  for(const row of digitRows){
    if(!row||row.length!==5||Array.from(row).some(x=>!Number.isInteger(x)||x<0||x>9))throw new Error("each historical row must contain five digits");
    let cell=0;for(const pos of positions)cell=cell*10+row[pos];
    counts[cell]++;
  }
  const denominator=digitRows.length+alpha,prior=alpha/cells;
  const target=new Float64Array(cells);
  for(let i=0;i<cells;i++)target[i]=(counts[i]+prior)/denominator;
  return target;
}

/**
 * Enumerate position subsets in deterministic lexicographic order and build
 * smoothed interaction targets. maxOrder=2 reproduces the ten-pair feature
 * family; orders 3-5 are exploratory extensions, never presumed superior.
 */
export function buildInteractionConstraints(digitRows, {minOrder=2,maxOrder=3,alpha=3000}={}) {
  if(!Number.isInteger(minOrder)||!Number.isInteger(maxOrder)||minOrder<2||maxOrder>5||minOrder>maxOrder)throw new Error("interaction orders must satisfy 2 <= minOrder <= maxOrder <= 5");
  if(!Array.isArray(digitRows)||!digitRows.length)throw new Error("nonempty digit history required");
  const constraints=[];
  function choose(prefix,next,remaining){
    if(remaining===0){
      constraints.push({positions:prefix,target:smoothedInteractionTarget(digitRows,prefix,alpha)});
      return;
    }
    for(let p=next;p<=5-remaining;p++)choose([...prefix,p],p+1,remaining-1);
  }
  for(let order=minOrder;order<=maxOrder;order++)choose([],0,order);
  return constraints;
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

/**
 * Construct a forecast-time ensemble from already-computed model forecasts.
 * Weights are derived strictly from losses with indices < forecastIndex.
 */
export function prequentialBlendAtForecast(modelForecasts, lossHistory, forecastIndex, options={}) {
  if(!Number.isInteger(forecastIndex)||forecastIndex<0)throw new Error("forecast index must be nonnegative");
  const forecastNames=Object.keys(modelForecasts||{}).sort();
  const lossNames=Object.keys(lossHistory||{}).sort();
  if(forecastNames.length<2||forecastNames.join("|")!==lossNames.join("|"))throw new Error("forecast and loss-history model registries must match");
  for(const name of forecastNames){
    if(!modelForecasts[name]||modelForecasts[name].length!==STATES)throw new Error("each forecast must contain 100000 outcomes");
    if(!Array.from(modelForecasts[name]).every(x=>Number.isFinite(x)&&x>=0))throw new Error("forecast probabilities must be finite and nonnegative");
    if(lossHistory[name].length<forecastIndex)throw new Error("loss history contains too few prior observations");
  }
  const weights=dynamicWeightsAt(lossHistory,forecastIndex,options);
  const joint=blendJointModels(modelForecasts,weights);
  return {joint,weights,historyObservationsUsed:forecastIndex,weightCutoffExclusive:forecastIndex};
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

/**
 * Complete nested chronological candidate evaluation. Hyperparameters/model
 * family are selected only on inner folds; the selected candidate is evaluated
 * once on the untouched outer interval. Callback must fit using fold.trainEnd
 * only and score only fold.validationStart..validationEnd.
 */
export function runNestedChronologicalSelection(candidates, split, evaluate) {
  if(!Array.isArray(candidates)||!candidates.length||!split||!Array.isArray(split.inner)||!split.inner.length||!split.outer||typeof evaluate!=="function")throw new Error("invalid nested evaluation inputs");
  const validFold=(fold,name)=>{
    for(const key of ["trainStart","trainEnd","validationStart","validationEnd"])if(!Number.isInteger(fold[key])||fold[key]<0)throw new Error("invalid "+name+" fold boundary");
    if(fold.trainStart!==0||fold.trainEnd<=fold.trainStart||fold.trainEnd>fold.validationStart||fold.validationStart>=fold.validationEnd)throw new Error("chronology violation in "+name+" fold");
  };
  split.inner.forEach((fold,i)=>validFold(fold,"inner "+i));
  const outer=split.outer;
  for(const key of ["trainStart","trainEnd","testStart","testEnd"])if(!Number.isInteger(outer[key])||outer[key]<0)throw new Error("invalid outer fold boundary");
  if(outer.trainStart!==0||outer.trainEnd!==outer.testStart||outer.testEnd<=outer.testStart)throw new Error("chronology violation in outer fold");
  if(split.inner.some(f=>f.validationEnd>outer.testStart))throw new Error("inner or outer split leaks across the outer test boundary");
  const seen=new Set();
  for(const candidate of candidates){
    const key=JSON.stringify(candidate);
    if(seen.has(key))throw new Error("duplicate candidate in frozen registry");
    seen.add(key);
  }
  const ranking=candidates.map(candidate=>{
    const foldLosses=split.inner.map(fold=>{
      const loss=evaluate(candidate,{trainStart:fold.trainStart,trainEnd:fold.trainEnd,validationStart:fold.validationStart,validationEnd:fold.validationEnd,role:"inner"});
      if(!Number.isFinite(loss)||loss<0)throw new Error("inner validation loss must be finite and nonnegative");
      return loss;
    });
    const validationObservations=split.inner.map(fold=>fold.validationEnd-fold.validationStart);
    const totalValidationObservations=validationObservations.reduce((a,b)=>a+b,0);
    const weightedLoss=foldLosses.reduce((sum,loss,i)=>sum+loss*validationObservations[i],0)/totalValidationObservations;
    return {candidate,foldLosses,validationObservations,totalValidationObservations,meanLoss:weightedLoss};
  }).sort((a,b)=>a.meanLoss-b.meanLoss);
  const selected=ranking[0].candidate;
  const outerLoss=evaluate(selected,{trainStart:split.outer.trainStart,trainEnd:split.outer.trainEnd,validationStart:split.outer.testStart,validationEnd:split.outer.testEnd,role:"outer"});
  if(!Number.isFinite(outerLoss)||outerLoss<0)throw new Error("outer test loss must be finite and nonnegative");
  return {selected,innerRanking:ranking,outer:{loss:outerLoss,testStart:split.outer.testStart,testEnd:split.outer.testEnd},candidateCount:candidates.length,innerFoldCount:split.inner.length};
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

/**
 * Conservative shrinkage toward the uniform joint baseline.
 * strength=0 returns the empirical/model distribution; strength=1 is uniform.
 * This is a candidate generator only; strength must be selected in inner OOS folds.
 */
export function shrinkJointTowardUniform(probability, strength) {
  if(!Number.isFinite(strength)||strength<0||strength>1)throw new Error("shrinkage strength must be in [0,1]");
  const p=normalizeProbability(probability), out=new Float64Array(STATES);
  const keep=1-strength, uniform=1/STATES;
  for(let i=0;i<STATES;i++)out[i]=keep*p[i]+strength*uniform;
  return normalizeProbability(out);
}

/** Independent-product joint baseline derived from five marginal vectors. */
export function independentJointFromMarginals(positionMarginals) {
  if(!Array.isArray(positionMarginals)||positionMarginals.length!==5)throw new Error("five position marginals required");
  const q=positionMarginals.map(v=>{
    if(!v||v.length!==10)throw new Error("each position marginal must have ten digits");
    const x=Float64Array.from(v);
    if(x.some(z=>!Number.isFinite(z)||z<0))throw new Error("invalid marginal probability");
    const sum=x.reduce((a,b)=>a+b,0);
    if(!(sum>0))throw new Error("zero marginal mass");
    for(let i=0;i<10;i++)x[i]/=sum;
    return x;
  });
  const p=new Float64Array(STATES);
  for(let s=0;s<STATES;s++){
    const digits=String(s).padStart(5,"0");
    let value=1;
    for(let k=0;k<5;k++)value*=q[k][Number(digits[k])];
    p[s]=value;
  }
  return normalizeProbability(p);
}

/** Multiclass probability diagnostics; ECE is computed on every digit probability, not only the argmax label. */
export function multiclassCalibration(predictions, outcomes, bins=10) {
  if(predictions.length!==outcomes.length||!predictions.length)throw new Error("prediction/outcome lengths must match and be nonempty");
  const confidence=[],correct=[];
  for(let t=0;t<predictions.length;t++){
    const p=predictions[t], y=outcomes[t];
    if(!p||p.length!==10||!Number.isInteger(y)||y<0||y>9)throw new Error("invalid multiclass calibration row");
    let sum=0;
    for(let d=0;d<10;d++){
      if(!Number.isFinite(p[d])||p[d]<0||p[d]>1)throw new Error("invalid class probability");
      sum+=p[d];confidence.push(p[d]);correct.push(y===d?1:0);
    }
    if(Math.abs(sum-1)>1e-10)throw new Error("class probabilities must sum to one");
  }
  return equalMassCalibration(confidence,correct,bins);
}

/** Proper-score comparison for a single categorical forecast. */
export function categoricalScores(probability, outcome) {
  if(!probability||probability.length!==10||!Number.isInteger(outcome)||outcome<0||outcome>9)throw new Error("invalid categorical forecast");
  let sum=0,brier=0;
  for(let d=0;d<10;d++){
    const p=probability[d];
    if(!Number.isFinite(p)||p<0)throw new Error("invalid categorical probability");
    sum+=p;
    const e=p-(d===outcome?1:0);brier+=e*e;
  }
  if(Math.abs(sum-1)>1e-10)throw new Error("categorical forecast not normalized");
  return {logLoss:-Math.log(Math.max(probability[outcome],Number.MIN_VALUE)),brier};
}

/** Proper-score comparison for a full 100,000-state forecast. */
export function jointScores(probability, outcomeIndex) {
  if(!Number.isInteger(outcomeIndex)||outcomeIndex<0||outcomeIndex>=STATES)throw new Error("invalid joint outcome index");
  const p=normalizeProbability(probability);
  let squares=0;
  for(const x of p)squares+=x*x;
  return {logLoss:-Math.log(Math.max(p[outcomeIndex],Number.MIN_VALUE)),brier:1-2*p[outcomeIndex]+squares};
}

/**
 * Log-domain generalized IPF. Avoids multiplicative underflow during fitting.
 * Final Float64 output can still underflow below the representable range; this
 * is reported explicitly rather than silently clipped.
 */
export function fitHigherOrderIPFLog(constraints, {iterations=35, initial=null, tolerance=1e-10}={}) {
  if(!Array.isArray(constraints)||!constraints.length||!Number.isInteger(iterations)||iterations<1||!Number.isFinite(tolerance)||tolerance<=0)throw new Error("invalid log-IPF configuration");
  const prepared=constraints.map(({positions,target})=>{
    if(!Array.isArray(positions)||positions.length<2||positions.length>5||new Set(positions).size!==positions.length||positions.some(x=>!Number.isInteger(x)||x<0||x>=5))throw new Error("invalid interaction positions");
    if(!target||target.length!==10**positions.length)throw new Error("interaction target has wrong dimension");
    const q=Float64Array.from(target);let sum=0;
    for(const x of q){if(!Number.isFinite(x)||x<=0)throw new Error("log-IPF targets must be positive and finite");sum+=x;}
    if(Math.abs(sum-1)>1e-10)throw new Error("interaction target must sum to one");
    const cells=Uint32Array.from({length:STATES},(_,s)=>{
      let c=0;for(const pos of positions)c=c*10+(Math.floor(s/10**(4-pos))%10);return c;
    });
    return {positions,target:q,cells};
  });
  const logp=new Float64Array(STATES);
  if(initial){
    const p=normalizeProbability(initial);
    for(let s=0;s<STATES;s++)logp[s]=p[s]>0?Math.log(p[s]):-Infinity;
    if(logp.some(x=>x===-Infinity))throw new Error("initial joint distribution must have strictly positive cells");
  }else logp.fill(-Math.log(STATES));
  const logsumexp=values=>{
    let max=-Infinity;for(const x of values)if(x>max)max=x;
    if(!Number.isFinite(max))return max;
    let sum=0;for(const x of values)sum+=Math.exp(x-max);
    return max+Math.log(sum);
  };
  const trace=[];
  let completedIterations=0;
  for(let it=0;it<iterations;it++){
    completedIterations=it+1;
    for(const {target,cells} of prepared){
      const maxima=new Float64Array(target.length);maxima.fill(-Infinity);
      for(let s=0;s<STATES;s++)if(logp[s]>maxima[cells[s]])maxima[cells[s]]=logp[s];
      const sums=new Float64Array(target.length);
      for(let s=0;s<STATES;s++)sums[cells[s]]+=Math.exp(logp[s]-maxima[cells[s]]);
      for(let c=0;c<target.length;c++){
        if(!Number.isFinite(maxima[c])||!(sums[c]>0))throw new Error("unreachable interaction cell in log-IPF");
      }
      for(let s=0;s<STATES;s++){
        const c=cells[s], logCurrent=maxima[c]+Math.log(sums[c]);
        logp[s]+=Math.log(target[c])-logCurrent;
      }
      const z=logsumexp(logp);
      if(!Number.isFinite(z))throw new Error("log-IPF normalization failed");
      for(let s=0;s<STATES;s++)logp[s]-=z;
    }
    let maxError=0;
    for(const {target,cells} of prepared){
      const maxima=new Float64Array(target.length);maxima.fill(-Infinity);
      for(let s=0;s<STATES;s++)if(logp[s]>maxima[cells[s]])maxima[cells[s]]=logp[s];
      const sums=new Float64Array(target.length);
      for(let s=0;s<STATES;s++)sums[cells[s]]+=Math.exp(logp[s]-maxima[cells[s]]);
      for(let c=0;c<target.length;c++)maxError=Math.max(maxError,Math.abs(Math.exp(maxima[c]+Math.log(sums[c]))-target[c]));
    }
    trace.push(maxError);
    if(maxError<=tolerance)break;
  }
  const probability=new Float64Array(STATES);let underflowCells=0;
  for(let s=0;s<STATES;s++){probability[s]=Math.exp(logp[s]);if(probability[s]===0)underflowCells++;}
  const normalized=normalizeProbability(probability);
  return {probability:normalized,iterations:completedIterations,converged:trace.at(-1)<=tolerance,maxMarginalError:trace.at(-1),maxMarginalErrorByIteration:trace,underflowCells};
}

/** Strict prequential wrapper: the forecast at index t can only use losses [0,t). */
export function dynamicWeightsAt(lossHistory, forecastIndex, options={}) {
  if(!Number.isInteger(forecastIndex)||forecastIndex<0)throw new Error("forecast index must be a nonnegative integer");
  const names=Object.keys(lossHistory);
  if(!names.length||names.some(name=>lossHistory[name].length<forecastIndex))throw new Error("loss history must contain only aligned observations before forecast index");
  const past=Object.fromEntries(names.map(name=>[name,lossHistory[name].slice(0,forecastIndex)]));
  return dynamicWeights(past,options);
}
