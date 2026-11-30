export const UNIFORM_P=1/100000;
export const UNIFORM_BRIER=1-UNIFORM_P;
export function brierScore(actualProbability,sumSquares){
  if(!(actualProbability>=0&&actualProbability<=1)||!(sumSquares>=0)||!Number.isFinite(actualProbability)||!Number.isFinite(sumSquares))throw new Error("invalid Brier inputs");
  return 1-2*actualProbability+sumSquares;
}
export function brierImprovement(actualProbability,sumSquares){
  return UNIFORM_BRIER-brierScore(actualProbability,sumSquares);
}
export function mixtureBrierImprovement(weight,expertActualProbability,expertSumSquares){
  if(!(weight>=0&&weight<=1)||!Number.isFinite(weight))throw new Error("invalid mixture weight");
  const p=(1-weight)*UNIFORM_P+weight*expertActualProbability;
  const sumSquares=(1-weight*weight)*UNIFORM_P+weight*weight*expertSumSquares;
  return brierImprovement(p,sumSquares);
}
