# Unified order-2-to-5 prequential evaluation protocol

Status: exploratory acceptance harness. This protocol does not certify predictive advantage.

## Frozen model families

For each forecast origin, the model is refit using only rows strictly earlier than the target draw. All four model families issue a normalized probability vector over all 100,000 five-digit outcomes.

- Order 2: all 10 ordered-position pairs.
- Order 3: all 10 ordered-position triples.
- Order 4: all 5 ordered-position quadruples.
- Order 5: the full five-position joint distribution.

Each interaction target is smoothed with a symmetric Dirichlet prior of total strength alpha=3000:
`target[cell] = (count[cell] + alpha / numberOfCells) / (trainingRows + alpha)`

For orders 2–4, generalized IPF starts from a uniform 100,000-cell joint distribution and applies constraints in lexicographic subset order. Each forecast permits at most 5 complete sweeps; it stops early only when the maximum absolute fitted-marginal error is <= 1e-10. The maximum residual is reported. A forecast family that does not meet the convergence gate is not eligible for acceptance. Order 5 is the direct smoothed full-joint target, equivalent to fitting its single full-order constraint exactly.

The five-sweep cap is a computationally locked candidate setting, not evidence that the fitted marginals converge. The separate convergence gate is mandatory.

## Dynamic ensemble and comparator

The dynamic ensemble blends the four joint distributions. Its weights are computed only from each model's realized joint log-losses strictly before the current forecast:

- trailing window: 200 prior forecasts;
- minimum history before adaptation: 100 forecasts (equal weights before then);
- temperature: 0.25;
- prior shrinkage strength: 100;
- minimum weight floor: 0.02.

The best-single comparator is selected at each forecast using only the same trailing prequential log-loss history. During the first 100 forecasts, ties resolve deterministically to order 2. The ensemble is compared against this causal comparator on both joint log-loss and joint Brier score.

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
