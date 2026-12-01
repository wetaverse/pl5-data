import test from "node:test";
import assert from "node:assert/strict";
import {normalizeProbability,marginal,referenceMarginal,equalMassCalibration,dynamicWeights,nestedChronologicalFolds,fitHigherOrderIPF,blendJointModels,ablationSummary,robustnessSummary,selectByInnerValidation,shrinkJointTowardUniform,independentJointFromMarginals,multiclassCalibration,categoricalScores,jointScores,fitHigherOrderIPFLog,dynamicWeightsAt,smoothedInteractionTarget,buildInteractionConstraints,runNestedChronologicalSelection,prequentialBlendAtForecast,STATES} from "./advanced-validation.mjs";

test("normalization rejects zero, negative, NaN and infinite mass",()=>{
  assert.throws(()=>normalizeProbability(new Float64Array(STATES)));
  const bad=new Float64Array(STATES);bad[0]=-1;assert.throws(()=>normalizeProbability(bad));
  const nan=new Float64Array(STATES);nan[0]=NaN;assert.throws(()=>normalizeProbability(nan));
  const inf=new Float64Array(STATES);inf[0]=Infinity;assert.throws(()=>normalizeProbability(inf));
});

test("normalization remains finite for extreme dynamic range",()=>{
  const p=new Float64Array(STATES);p[0]=Number.MIN_VALUE;p[99999]=1e300;
  const q=normalizeProbability(p);
  assert.ok(Math.abs(q.reduce((a,b)=>a+b,0)-1)<1e-10);
  assert.ok(q.every(Number.isFinite));
});

test("production marginal equals independent string-decoding implementation",()=>{
  const p=new Float64Array(STATES);for(let i=0;i<STATES;i++)p[i]=(i%113)+1;
  const q=normalizeProbability(p);
  for(const positions of [[0],[4],[0,2],[1,3],[0,1,2],[0,1,2,3,4]]){
    const a=marginal(q,positions),b=referenceMarginal(q,positions);
    assert.equal(a.length,b.length);
    for(let i=0;i<a.length;i++)assert.ok(Math.abs(a[i]-b[i])<1e-12);
    assert.ok(Math.abs(a.reduce((x,y)=>x+y,0)-1)<1e-12);
  }
});

test("equal-mass calibration handles tied confidence and reports all observations",()=>{
  const r=equalMassCalibration([.1,.1,.2,.8,.9,.9],[false,true,false,true,true,false],3);
  assert.equal(r.bins.reduce((s,x)=>s+x.n,0),6);
  assert.ok(r.ece>=0&&r.ece<=1);
});

test("dynamic weights remain normalized, floored and equal before minimum history",()=>{
  const short={a:Array(20).fill(.2),b:Array(20).fill(.3)};
  assert.deepEqual(dynamicWeights(short),{a:.5,b:.5});
  const losses={a:Array(200).fill(.2),b:Array(200).fill(.4)};
  const w=dynamicWeights(losses);
  assert.ok(Math.abs(w.a+w.b-1)<1e-12);
  assert.ok(w.a>=.02&&w.b>=.02&&w.a>w.b);
});

test("nested folds are chronological and outer test is untouched",()=>{
  const f=nestedChronologicalFolds(2000,{outerTestSize:200,innerFolds:4,minTrain:600});
  assert.equal(f.outer.testStart,1800);
  assert.equal(f.outer.testEnd,2000);
  for(const x of f.inner){
    assert.equal(x.trainStart,0);
    assert.ok(x.trainEnd<=x.validationStart);
    assert.ok(x.validationStart<x.validationEnd);
    assert.ok(x.validationEnd<=f.outer.testStart);
  }
});

test("higher-order IPF fits a smoothed triple interaction target",()=>{
  const source=new Float64Array(STATES);
  for(let s=0;s<STATES;s++)source[s]=(Math.floor(s/1000)===0?2:1);
  const q=normalizeProbability(source);
  const target=marginal(q,[0,1,2]);
  const fitted=fitHigherOrderIPF([{positions:[0,1,2],target}],{iterations:2});
  assert.ok(fitted.maxMarginalError<1e-12);
  assert.ok(Math.abs(fitted.probability.reduce((a,b)=>a+b,0)-1)<1e-12);
});

test("higher-order IPF rejects zero cells and malformed target distributions",()=>{
  const target=new Float64Array(1000);target.fill(.001);target[0]=0;
  assert.throws(()=>fitHigherOrderIPF([{positions:[0,1,2],target}]));
  const bad=new Float64Array(1000);bad.fill(.001);bad[0]=.002;
  assert.throws(()=>fitHigherOrderIPF([{positions:[0,1,2],target:bad}]));
});

test("joint ensemble preserves normalization and exact weighted mixture",()=>{
  const a=new Float64Array(STATES),b=new Float64Array(STATES);a.fill(1/STATES);b.fill(1/STATES);a[0]+=.000001;a[1]-=.000001;
  const pa=normalizeProbability(a),pb=normalizeProbability(b);
  const p=blendJointModels({a:pa,b:pb},{a:.7,b:.3});
  assert.ok(Math.abs(p.reduce((x,y)=>x+y,0)-1)<1e-10);
  assert.ok(Math.abs(p[0]-(.7*pa[0]+.3*pb[0]))<1e-15);
  assert.throws(()=>blendJointModels({a:pa,b:pb},{a:.6,b:.3}));
});

test("ablation and robustness diagnostics expose negative contributions and drift",()=>{
  const a=ablationSummary(.8,{withoutHigherOrder:.9,withoutEnsemble:.7});
  assert.equal(a.withoutHigherOrder.helps,true);
  assert.equal(a.withoutEnsemble.helps,false);
  const r=robustnessSummary(.8,[{name:"short-window",loss:.95},{name:"shifted",loss:1.1}]);
  assert.equal(r.worstAbsoluteDelta,.30000000000000004);
});

test("nested candidate selection uses validation folds only",()=>{
  const folds=[{id:1},{id:2},{id:3}];
  const r=selectByInnerValidation([{alpha:10},{alpha:100}],folds,(candidate,fold)=>candidate.alpha===10?.2+fold.id*.001:.3);
  assert.equal(r.selected.alpha,10);
  assert.equal(r.ranking.length,2);
});

test("uniform shrinkage is normalized, bounded and reaches exact uniform baseline",()=>{
  const p=new Float64Array(STATES);p[0]=.5;p.fill(.5/(STATES-1),1);
  const q=shrinkJointTowardUniform(p,1);
  assert.ok(Math.abs(q.reduce((a,b)=>a+b,0)-1)<1e-10);
  assert.ok(q.every(x=>Math.abs(x-1/STATES)<1e-15));
  assert.throws(()=>shrinkJointTowardUniform(p,1.1));
});

test("independent product baseline preserves each supplied marginal",()=>{
  const m=Array.from({length:5},()=>Float64Array.from({length:10},(_,i)=>(i+1)/55));
  const p=independentJointFromMarginals(m);
  for(let pos=0;pos<5;pos++){
    const got=marginal(p,[pos]);
    for(let d=0;d<10;d++)assert.ok(Math.abs(got[d]-m[pos][d])<1e-12);
  }
});

test("multiclass calibration and proper scores validate full probability vectors",()=>{
  const p=[.1,.1,.1,.1,.1,.1,.1,.1,.1,.1];
  const c=multiclassCalibration([p,p],[0,9],5);
  assert.ok(c.ece>=0&&c.ece<=1);
  assert.ok(Math.abs(categoricalScores(p,0).logLoss-Math.log(10))<1e-12);
  const joint=new Float64Array(STATES);joint.fill(1/STATES);
  assert.ok(Math.abs(jointScores(joint,0).logLoss-Math.log(STATES))<1e-12);
  assert.throws(()=>multiclassCalibration([[.2,.2],[.5,.5]],[0,1]));
});

test("log-domain higher-order IPF converges on compatible triple target",()=>{
  const source=new Float64Array(STATES);
  for(let s=0;s<STATES;s++)source[s]=(Math.floor(s/1000)===0?3:1);
  const target=marginal(normalizeProbability(source),[0,1,2]);
  const fit=fitHigherOrderIPFLog([{positions:[0,1,2],target}],{iterations:3});
  assert.equal(fit.converged,true);
  assert.ok(fit.maxMarginalError<1e-10);
  assert.equal(fit.underflowCells,0);
});

test("log-domain IPF stops immediately after convergence and reports actual sweeps",()=>{
  const target=new Float64Array(1000);target.fill(.001);
  const fit=fitHigherOrderIPFLog([{positions:[0,1,2],target}],{iterations:35,tolerance:1e-10});
  assert.equal(fit.converged,true);
  assert.equal(fit.iterations,1);
  assert.equal(fit.maxMarginalErrorByIteration.length,1);
  assert.throws(()=>fitHigherOrderIPFLog([{positions:[0,1,2],target}],{iterations:35,tolerance:0}));
  assert.throws(()=>fitHigherOrderIPFLog([{positions:[0,1,2],target}],{iterations:35,tolerance:NaN}));
});

test("log-domain IPF reports incompatible constraints instead of claiming convergence",()=>{
  const pair=new Float64Array(100);pair.fill(.01);
  const triple=new Float64Array(1000);triple.fill(.001);
  triple[0]=.01;for(let i=1;i<1000;i++)triple[i]=.99/999;
  const fit=fitHigherOrderIPFLog([{positions:[0,1],target:pair},{positions:[0,1,2],target:triple}],{iterations:2});
  assert.equal(fit.converged,false);
  assert.ok(fit.maxMarginalError>1e-10);
});

test("dynamic ensemble weights are invariant to future outcomes",()=>{
  const base={a:Array(150).fill(.2),b:Array(150).fill(.3)};
  const changed={a:[...base.a,...Array(50).fill(100)],b:[...base.b,...Array(50).fill(.001)]};
  const a=dynamicWeightsAt(base,150,{window:100,minObservations:50});
  const b=dynamicWeightsAt(changed,150,{window:100,minObservations:50});
  assert.deepEqual(a,b);
  assert.throws(()=>dynamicWeightsAt({a:[.1],b:[]},1));
});

import {referenceJointMarginal,referenceFitIPF} from "./independent-reference.mjs";

test("independent string-decoded full IPF reproduces production pair updates",()=>{
  const source=new Float64Array(STATES);
  for(let s=0;s<STATES;s++)source[s]=1+(s%127)/127;
  const q=normalizeProbability(source);
  const constraints=[[0,1],[1,3],[2,4]].map(positions=>({positions,target:referenceJointMarginal(Array.from(q),positions)}));
  const production=fitHigherOrderIPF(constraints,{iterations:2}).probability;
  const independent=referenceFitIPF(constraints,{iterations:2});
  let max=0;
  for(let s=0;s<STATES;s++)max=Math.max(max,Math.abs(production[s]-independent[s]));
  assert.ok(max<2e-14,"independent full joint mismatch: "+max);
});

test("calibration rejects non-binary labels and dynamic weights reject invalid histories early",()=>{
  assert.throws(()=>equalMassCalibration([.2,.8],["yes",false],2));
  assert.throws(()=>dynamicWeights({a:[.2,NaN],b:[.3,.4]},{minObservations:10}));
  assert.throws(()=>dynamicWeights({a:[.2],b:[.3]},{window:1.5}));
});


test("independent reference cross-check covers all ten pair constraints",()=>{
  const source=new Float64Array(STATES);
  for(let s=0;s<STATES;s++)source[s]=1+(s%251)/251;
  const q=normalizeProbability(source);
  const pairs=[];
  for(let i=0;i<5;i++)for(let j=i+1;j<5;j++)pairs.push([i,j]);
  const constraints=pairs.map(positions=>({positions,target:referenceJointMarginal(Array.from(q),positions)}));
  const production=fitHigherOrderIPF(constraints,{iterations:1}).probability;
  const independent=referenceFitIPF(constraints,{iterations:1});
  let max=0;
  for(let s=0;s<STATES;s++)max=Math.max(max,Math.abs(production[s]-independent[s]));
  assert.ok(max<5e-14,"all-pair independent reference mismatch: "+max);
});


test("higher-order target builder preserves ordered digits and Dirichlet smoothing",()=>{
  const rows=[[0,1,2,3,4],[0,1,2,8,9],[9,8,7,6,5]];
  const pair=smoothedInteractionTarget(rows,[0,1],300);
  assert.equal(pair.length,100);
  assert.ok(Math.abs(pair[1]-(2+3)/(3+300))<1e-15);
  assert.ok(Math.abs(pair.reduce((a,b)=>a+b,0)-1)<1e-12);
  const triple=smoothedInteractionTarget(rows,[0,1,2],300);
  assert.equal(triple.length,1000);
  assert.ok(Math.abs(triple[12]-(2+.3)/(303))<1e-15);
  assert.throws(()=>smoothedInteractionTarget(rows,[0,0],300));
  assert.throws(()=>smoothedInteractionTarget([[0,1,2,3,10]],[0,1],300));
  assert.throws(()=>smoothedInteractionTarget(rows,[0,1],0));
});


test("interaction-family builder enumerates all subsets deterministically through order five",()=>{
  const rows=[[0,1,2,3,4],[9,8,7,6,5],[1,2,3,4,5]];
  const pair=buildInteractionConstraints(rows,{minOrder:2,maxOrder:2});
  const throughThree=buildInteractionConstraints(rows,{minOrder:2,maxOrder:3});
  const throughFive=buildInteractionConstraints(rows,{minOrder:2,maxOrder:5});
  assert.equal(pair.length,10);
  assert.equal(throughThree.length,20);
  assert.equal(throughFive.length,26);
  assert.deepEqual(throughFive.map(x=>x.positions),buildInteractionConstraints(rows,{minOrder:2,maxOrder:5}).map(x=>x.positions));
  assert.deepEqual(throughFive.at(-1).positions,[0,1,2,3,4]);
  assert.equal(throughFive.at(-1).target.length,100000);
  assert.throws(()=>buildInteractionConstraints(rows,{minOrder:1,maxOrder:3}));
  assert.throws(()=>buildInteractionConstraints(rows,{minOrder:4,maxOrder:3}));
});


test("nested selector chooses only on inner folds and evaluates outer test once",()=>{
  const split={
    inner:[
      {trainStart:0,trainEnd:10,validationStart:10,validationEnd:15},
      {trainStart:0,trainEnd:15,validationStart:15,validationEnd:20}
    ],
    outer:{trainStart:0,trainEnd:20,testStart:20,testEnd:25}
  };
  const calls=[];
  const result=runNestedChronologicalSelection([{order:2},{order:3}],split,(candidate,fold)=>{
    calls.push({order:candidate.order,role:fold.role,start:fold.validationStart,end:fold.validationEnd});
    return fold.role==="outer"?.4:(candidate.order===3?.2:.3);
  });
  assert.equal(result.selected.order,3);
  assert.equal(result.outer.loss,.4);
  assert.equal(calls.filter(x=>x.role==="outer").length,1);
  assert.ok(calls.filter(x=>x.role==="inner").every(x=>x.end<=20));
});

test("nested selector rejects duplicated candidates and outer leakage",()=>{
  const split={inner:[{trainStart:0,trainEnd:10,validationStart:10,validationEnd:20}],outer:{trainStart:0,trainEnd:20,testStart:20,testEnd:30}};
  assert.throws(()=>runNestedChronologicalSelection([{a:1},{a:1}],split,()=>.2));
  const bad={...split,inner:[{trainStart:0,trainEnd:10,validationStart:10,validationEnd:21}]};
  assert.throws(()=>runNestedChronologicalSelection([{a:1}],bad,()=>.2));
});


test("prequential ensemble uses only losses strictly before forecast index",()=>{
  const a=new Float64Array(STATES),b=new Float64Array(STATES);
  a.fill(1/STATES);b.fill(1/STATES);a[0]=2/STATES;b[1]=2/STATES;
  const normalize=x=>{const s=x.reduce((u,v)=>u+v,0);for(let i=0;i<x.length;i++)x[i]/=s;};
  normalize(a);normalize(b);
  const losses={a:[.2,.3,.1],b:[.4,.2,.5]};
  const early=prequentialBlendAtForecast({a,b},losses,2,{minObservations:1,window:10,temperature:.1,priorStrength:0,floor:0});
  const altered={a:[.2,.3,1000],b:[.4,.2,0]};
  const same=prequentialBlendAtForecast({a,b},altered,2,{minObservations:1,window:10,temperature:.1,priorStrength:0,floor:0});
  assert.deepEqual(early.weights,same.weights);
  assert.equal(early.historyObservationsUsed,2);
  assert.equal(early.weightCutoffExclusive,2);
  assert.ok(Math.abs(early.joint.reduce((s,x)=>s+x,0)-1)<1e-10);
});

test("prequential ensemble rejects mismatched model registries and future-short histories",()=>{
  const p=new Float64Array(STATES);p.fill(1/STATES);
  assert.throws(()=>prequentialBlendAtForecast({a:p,b:p},{a:[.2],c:[.3]},1));
  assert.throws(()=>prequentialBlendAtForecast({a:p,b:p},{a:[],b:[]},1));
});

test("independent full-state audit cross-checks all 25 pair-to-four-way updates without a tautological five-way overwrite",()=>{
  const source=new Float64Array(STATES);
  for(let s=0;s<STATES;s++)source[s]=1+((s*7919)%100003)/100003;
  const q=normalizeProbability(source);
  const constraints=[];
  for(let order=2;order<=4;order++){
    const choose=(prefix,next)=>{
      if(prefix.length===order){
        constraints.push({positions:prefix,target:referenceJointMarginal(Array.from(q),prefix)});
        return;
      }
      for(let pos=next;pos<=5-(order-prefix.length);pos++)choose([...prefix,pos],pos+1);
    };
    choose([],0);
  }
  assert.equal(constraints.length,25);
  // A five-way constraint determines every state directly. Including it last
  // would overwrite all earlier updates and make this independence test trivial.
  const production=fitHigherOrderIPF(constraints,{iterations:3}).probability;
  const independent=referenceFitIPF(constraints,{iterations:3});
  let maxAbsoluteError=0;
  for(let state=0;state<STATES;state++)maxAbsoluteError=Math.max(maxAbsoluteError,Math.abs(production[state]-independent[state]));
  assert.ok(maxAbsoluteError<5e-14,"full-state independent reproduction mismatch: "+maxAbsoluteError);
  // The 25 smoothed interaction targets are not guaranteed to be mutually
  // compatible at finite sample sizes. This test audits implementation parity,
  // not exact satisfaction of every target after only three IPF sweeps.
});

test("nested selection pools unequal validation folds by observation count",()=>{
  const split={
    inner:[
      {trainStart:0,trainEnd:10,validationStart:10,validationEnd:110},
      {trainStart:0,trainEnd:110,validationStart:110,validationEnd:111}
    ],
    outer:{trainStart:0,trainEnd:111,testStart:111,testEnd:121}
  };
  const result=runNestedChronologicalSelection([{name:"A"},{name:"B"}],split,(candidate,fold)=>{
    if(candidate.name==="A")return fold.validationStart===10?0:1;
    return .1;
  });
  assert.equal(result.selected.name,"A");
  assert.ok(Math.abs(result.innerRanking[0].meanLoss-1/101)<1e-12);
  assert.equal(result.innerRanking[0].totalValidationObservations,101);
  assert.deepEqual(result.innerRanking[0].validationObservations,[100,1]);
});
