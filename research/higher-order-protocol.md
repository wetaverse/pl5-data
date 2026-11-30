# Unified order-2-to-5 prequential evaluation protocol

Status: exploratory acceptance harness. This protocol does not certify predictive advantage.

## Frozen model families

For each forecast origin, the model is refit using only rows strictly earlier than the target draw. All four model families issue a normalized probability vector over all 100,000 five-digit outcomes.

- Order 2: all 10 ordered-position pairs.
- Order 3: all 10 ordered-position triples.
- Order 4: all 5 ordered-position quadruples.
- Order 5: the full five-position joint distribution.

Each interaction target is smoothed with a symmetric Dirichlet prior of 30 pseudo-counts per cell (total strength scales with the state-space size): `alpha_k = 30 * 10^k` for order k, and `target[cell] = (count[cell] + 30) / (trainingRows + 30 * 10^k)`. This prevents the per-cell prior from collapsing by a factor of ten at every increase in interaction order.

For orders 2–4, generalized IPF starts from a uniform 100,000-cell joint distribution at the first forecast and warm-starts each subsequent forecast from the preceding forecast's fitted joint distribution and applies constraints in lexicographic subset order. Each forecast permits at most 35 complete sweeps; it stops early only when the maximum absolute fitted-marginal error is <= 1e-7. The maximum residual is reported. A forecast family that does not meet the convergence gate is not eligible for acceptance. Order 5 is the direct smoothed full-joint target, equivalent to fitting its single full-order constraint exactly.

The 10-sweep cap is a computationally locked candidate setting, not evidence that the fitted marginals converge. The separate convergence gate is mandatory.

## Dynamic ensemble and comparator

The dynamic ensemble blends the four joint distributions plus the uniform distribution as a fifth expert, using a fixed-share Bayesian/exponential-weights update on realized joint log-loss:

- a fixed prior at the start of each 200-forecast epoch: 95% uniform, 1.25% each for orders 2, 3, 4 and 5;
- at forecast t, each model weight is proportional to exp(- cumulative log-loss over earlier forecasts in the current epoch);
- current target outcomes are appended only after all forecasts are scored.

This is causal and has a log-loss regret bound within each epoch: cumulative mixture log-loss is at most -log(prior mass of the best fixed component) above that component in that epoch; for the uniform expert this is -log(0.95). This bound does not guarantee strict improvement on every epoch, does not apply to Brier score, and does not guarantee superiority over a comparator that changes its selected model every forecast. The evaluation therefore still tests empirical performance against the trailing-200 prequential best-single comparator.

## Common evaluation

All model families, the dynamic ensemble, and the uniform random baseline use identical expanding-window forecast origins and identical target draws. The last 2,000 historical draws are split into two adjacent, non-overlapping 1,000-draw blocks. Each forecast is generated before revealing its target result.

Primary tests per block:
1. Four order families plus dynamic ensemble versus uniform baseline, each on joint log-loss and joint Brier (10 tests).
2. Dynamic ensemble versus the past-selected best single model on joint log-loss and joint Brier (2 tests).

All 24 tests across both blocks form one Holm family. The confirmatory improvement direction is positive. Circular moving-block bootstrap uses block length 20, 2,000 resamples and fixed seed 20261130 in the primary evaluator.

## Independent re-analysis and acceptance limitations

A separate script independently recomputes the 24 inferential tests from the frozen per-draw score differences using 4,000 circular-block resamples and a separate xorshift32 random generator. This is an independent statistical re-analysis, not an independent forecast-engine reproduction.

Acceptance remains blocked until:
- all convergence and statistical gates pass in both blocks;
- the historical candidate/model-search registry is complete and its multiplicity penalty is handled;
- an independently implemented forecast engine reproduces the forecasts and scores;
- an untouched prospective 2,000-draw replication is completed without changing model parameters or excluding unfavorable outcomes.

Retrospective performance alone cannot establish a reliable lottery-prediction edge.
