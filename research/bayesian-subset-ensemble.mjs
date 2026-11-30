/**
 * Online Bayesian subset ensemble for five ordered decimal digits.
 *
 * Each expert is a proper full-joint distribution: a Dirichlet-multinomial
 * predictive distribution on one subset of positions, uniform on omitted
 * positions. The uniform expert is retained explicitly. Posterior expert
 * weights are updated only after the observed draw is scored.
 *
 * This is a subset-dependence ensemble, NOT a pure log-linear interaction
 * decomposition. Do not label it as isolated higher-order interaction.
 */
const K = 5;
const STATES = 100000;
const DEFAULT_ALPHA_PER_CELL = 30;

function subsets() {
  const out = [];
  for (let mask = 1; mask < (1 << K); mask++) {
    const positions = [];
    for (let i = 0; i < K; i++) if (mask & (1 << i)) positions.push(i);
    out.push(positions);
  }
  return out;
}
const SPECS = subsets().map(positions => ({
  positions,
  cells: 10 ** positions.length,
  counts: new Float64Array(10 ** positions.length),
  alpha: DEFAULT_ALPHA_PER_CELL * 10 ** positions.length,
  key(digits) {
    let x = 0;
    for (const p of positions) x = x * 10 + digits[p];
    return x;
  }
}));

function parseDigits(value) {
  const s = Array.isArray(value) ? value.join("") : String(value);
  if (!/^\d{5}$/.test(s)) throw new Error("outcome must be exactly five digits, preserving leading zeroes");
  return s.split("").map(Number);
}
function logSumExp(values) {
  const m = Math.max(...values);
  let z = 0;
  for (const x of values) z += Math.exp(x - m);
  return m + Math.log(z);
}

export class BayesianSubsetEnsemble {
  constructor({ alphaPerCell = DEFAULT_ALPHA_PER_CELL, uniformPrior = 0.5 } = {}) {
    if (!(alphaPerCell > 0) || !Number.isFinite(alphaPerCell)) throw new Error("alphaPerCell must be positive");
    if (!(uniformPrior > 0 && uniformPrior < 1)) throw new Error("uniformPrior must be in (0,1)");
    this.alphaPerCell = alphaPerCell;
    this.uniformPrior = uniformPrior;
    this.n = 0;
    this.specs = SPECS.map(s => ({
      positions: s.positions.slice(),
      cells: s.cells,
      counts: new Float64Array(s.cells),
      alpha: alphaPerCell * s.cells
    }));
    this.logWeights = [Math.log(uniformPrior), ...this.specs.map(() => Math.log((1 - uniformPrior) / this.specs.length))];
  }

  expertProbability(spec, digits) {
    let cell = 0;
    for (const p of spec.positions) cell = cell * 10 + digits[p];
    const marginal = (spec.counts[cell] + this.alphaPerCell) / (this.n + spec.alpha);
    return marginal / (10 ** (K - spec.positions.length));
  }

  probabilities(value) {
    const digits = parseDigits(value);
    const weights = this.posteriorWeights();
    const result = new Float64Array(this.specs.length + 1);
    result[0] = 1 / STATES;
    for (let i = 0; i < this.specs.length; i++) result[i + 1] = this.expertProbability(this.specs[i], digits);
    let p = 0;
    for (let i = 0; i < result.length; i++) p += weights[i] * result[i];
    return p;
  }

  posteriorWeights() {
    const z = logSumExp(this.logWeights);
    return this.logWeights.map(x => Math.exp(x - z));
  }

  /** Score first, then call update with the revealed outcome. */
  update(value) {
    const digits = parseDigits(value);
    const weights = this.posteriorWeights();
    const probs = new Float64Array(this.specs.length + 1);
    probs[0] = 1 / STATES;
    for (let i = 0; i < this.specs.length; i++) probs[i + 1] = this.expertProbability(this.specs[i], digits);
    let mixture = 0;
    for (let i = 0; i < probs.length; i++) mixture += weights[i] * probs[i];
    if (!(mixture > 0) || !Number.isFinite(mixture)) throw new Error("invalid mixture probability");

    for (let i = 0; i < this.logWeights.length; i++) this.logWeights[i] += Math.log(probs[i]);
    for (const spec of this.specs) {
      let cell = 0;
      for (const p of spec.positions) cell = cell * 10 + digits[p];
      spec.counts[cell]++;
    }
    this.n++;
    return { probability: mixture, logLoss: -Math.log(mixture), uniformLogLoss: Math.log(STATES), weights };
  }

  /** Materialize a normalized 100,000-state joint forecast for the next draw. */
  forecastVector() {
    const weights = this.posteriorWeights();
    const out = new Float64Array(STATES);
    for (let state = 0; state < STATES; state++) {
      const digits = String(state).padStart(5, "0").split("").map(Number);
      let p = weights[0] / STATES;
      for (let i = 0; i < this.specs.length; i++) p += weights[i + 1] * this.expertProbability(this.specs[i], digits);
      out[state] = p;
    }
    let sum = 0;
    for (const p of out) sum += p;
    if (Math.abs(sum - 1) > 1e-9) throw new Error("joint forecast does not normalize: " + sum);
    return out;
  }

  snapshot() {
    return {
      observations: this.n,
      expertCount: this.specs.length + 1,
      expertOrders: [1, 2, 3, 4, 5],
      posteriorWeights: {
        uniform: this.posteriorWeights()[0],
        bySubset: this.specs.map((s, i) => ({ positions: s.positions.map(x => x + 1), weight: this.posteriorWeights()[i + 1] }))
      }
    };
  }
}

export { STATES as JOINT_STATE_COUNT };
