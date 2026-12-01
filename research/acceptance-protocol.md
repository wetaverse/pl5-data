# PL5 model acceptance protocol (locked constraints + blockers)

Status: **BLOCKED — no publishable predictive model**.

This protocol distinguishes model engineering from empirical predictive evidence. A numerically correct model is not thereby a model with predictive advantage.

## Fixed evaluation contract

- Five ordered digit positions; full joint state space has 100,000 outcomes.
- Every forecast for draw t uses only draws strictly earlier than t.
- Two disjoint chronological out-of-sample blocks of 1,000 draws each.
- Report joint and five position-wise log-loss and multiclass Brier scores, calibration, and moving-block bootstrap confidence intervals.
- Compare with uniform position and uniform 1/100000 joint baselines.
- Apply Holm correction across the registered 24 primary tests.
- No parameter changes, model substitutions, selective date ranges, or post-result edits during a locked evaluation.

## Locked pairwise IPF v1

- Alpha = 3000; exactly 35 complete IPF sweeps.
- Pair target: (count + alpha/100) / (N + alpha); uniform initial joint distribution; fixed lexicographic constraint order.
- All 10 pair constraints are fitted on the five positions.
- Normalize the complete 100,000-state joint distribution and derive position forecasts only by marginalization.
- Bootstrap uses circular moving blocks of length 20, 2,000 resamples, fixed seed 20261130.
- Holm correction covers 24 log-loss/Brier tests: five positional metrics and joint metrics in both blocks.

## Higher-order and ensemble safeguards

- Compare orders 2 through 5 on identical strict-prequential forecasts.
- Dynamic weights use only prior realized losses; current and future outcomes are excluded.
- Model registries must match exactly; missing history is an error.
- Blended joint probabilities must be normalized; marginals derive from the joint.
- A dynamic ensemble earns no acceptance credit unless it beats uniform and the past-selected best single model on untouched outer periods under the registered tests.
- Fixed-share regret guarantees are mathematical bounds, not evidence of predictive advantage.
- Complete candidate registry and untouched prospective replication remain mandatory for formal acceptance.

## 65-test randomness and dependence audit

The diagnostic family is fixed at 65 tests:
1. Five per-position marginal uniformity tests against the discrete uniform null.
2. Ten within-draw position-pair association tests, preserving both observed marginals by permutation.
3. Fifty ordered cross-position temporal tests: every source position × target position at lags 1 and 2, preserving the target marginal by permutation.

Use deterministic seeds, at least 1,999 Monte Carlo/permutation replicates, empirical p-value (exceedances + 1)/(replicates + 1), and one Holm correction across all 65 tests. The minimum attainable p-value is 0.0005, permitting the first Holm threshold 0.05/65 to be crossed. This audit is diagnostic only: significance does not establish predictive value, and non-significance does not prove independence or perfect randomness.

Synthetic tests must verify planted marginal bias, within-draw association, and cross-position lag dependence, plus exact family cardinality and input validation.

## Reproduction and data provenance

- Independent implementation must decode states, count targets, fit the joint model, and compare all 100,000 probabilities at specified checkpoints. Importing the production fitting function is not independent implementation.
- Boundary-vector reproduction does not equal reproduction of all 2,000 rolling forecasts.
- Forecast hashes and a local hash chain do not prove pre-draw publication time. Prospective confirmation requires an immutable externally timestamped publication before each draw.
- Preserve leading zeros; validate period order, duplicates, missing periods, dates, and five-digit format.
- Fail closed on source conflicts, incomplete history, missing forecasts, non-finite probabilities, or probability sums outside tolerance.

## Model-switching rule

Only completed, pre-registered independent confirmatory failures count toward the three-strike retirement rule. Engineering tests, incomplete runs, and infrastructure failures do not count. Three consecutive confirmatory failures retire the family; preserve all failed evidence and register a materially different family before testing.

## Current evidence and decision

The completed 2,000-draw evaluation of orders 2–5 and dynamic fusion did not pass:
- every model beating uniform in both blocks;
- dynamic fusion beating the prequentially selected best single model in both blocks;
- all 24 Holm-adjusted primary tests;
- complete candidate-registry review;
- untouched prospective replication.

The independent statistical recheck confirmed the failed gates. The dynamic mixture's fixed-share regret bound passed, but this is a theoretical guarantee, not empirical superiority. The position-marginal, positional-transition, hierarchical pure-interaction, and Bayesian subset alternatives also did not demonstrate a robust accepted edge.

The initial randomness audit was only 20 tests (10 same-draw pairs and 10 same-position temporal tests). It is superseded by the 65-test protocol above. Until the 65-test implementation and its synthetic tests pass, the diagnostic audit is incomplete.

**Decision: no predictive model is accepted; no numerical predictive edge is claimed.** A daily model calculation may be produced as a reproducible model output, but it must not be represented as proven to outperform chance until the acceptance gates pass.
