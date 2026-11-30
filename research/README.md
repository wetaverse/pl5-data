# PL5 locked IPF acceptance harness

Run on Node.js 22:
```bash
node research/evaluate-ipf.mjs pl5_5digit.csv
```

The script performs a strictly chronological expanding-window evaluation on the final two non-overlapping 1,000-draw blocks in the archive. Every forecast for draw t is fitted only on rows [0,t). It records a JSON report and never emits a betting pick.

## Fully specified model

For every ordered position pair i<j, estimate a 100-cell smoothed target:
q_ij(a,b) = (C_ij(a,b) + alpha/100)/(N+alpha), alpha=3000.
The corresponding univariate target is (C_i(a)+alpha/10)/(N+alpha); all pair targets share these exact univariate margins.

Initialize P(x_1,...,x_5)=10^-5. In lexicographic pair order (1,2),(1,3),...,(4,5), perform 35 complete sweeps. For each pair:
P_new(x)=P_old(x)*q_ij(x_i,x_j)/M_ij(x_i,x_j),
where M_ij is the current pair marginal obtained by summing the current joint table over the other three positions. Normalize P after each pair update. All cells are strictly positive from the symmetric Dirichlet smoothing. The final joint table is the forecast; position forecasts are derived only by summing this joint table.

Because 35 sweeps are finite, the script measures and reports maximum absolute errors against all ten pair targets and all five univariate targets. These are diagnostics, not silently assumed to be zero. A consistency error above 1e-10 blocks acceptance.

## Scoring and multiplicity

Primary tests: paired Log-loss and multiclass Brier improvement over uniform for five position marginals and the full joint distribution. Holm correction is applied jointly to all 24 primary tests: five positional Log-loss, five positional Brier, joint Log-loss, and joint Brier in each of the two blocks. Calibration and exact five-digit hits are descriptive; moving-block-bootstrap 95% intervals are reported for both proper scores. Bootstrap is circular moving-block, length 20, 2,000 resamples, fixed seed 20261130.

Only one candidate is registered in v1. Because the full historical list of previously explored candidates is not recoverable from the research record, the global model-search penalty is marked incomplete and acceptance is blocked. Any explored candidate or hyperparameter variant must be added to the registry before evaluation; the confirmatory family must then include every model × primary endpoint test. No winner selection on the holdout is allowed. For a formal data-snooping-safe comparison among many candidate models, run a nested prequential selection procedure or a max-statistic block bootstrap on the complete frozen candidate registry; do not report the best candidate's unadjusted p-value.

## Interpretation warning

The final 2,000 archive rows are a retrospective holdout, not a prospective untouched confirmation if they have informed prior design choices. A successful retrospective result is exploratory. A new untouched future 2,000-draw confirmation is still required before any claim of stable predictive advantage. Lottery fairness means all exact five-digit outcomes retain theoretical probability 1/100000.


## Reproducible unified runner and Bayesian subset model

The existing research branch is `validation/pl5-acceptance-harness`. It contains the locked pairwise IPF evaluator, order-2-to-5 prequential evaluator, independent reference implementation, forecast ledger, and statistical recheck. The root `main` branch is the live data archive and does not currently contain the research directory.

Run the committed integrity checks with Node.js 22:

```bash
node research/run-all.mjs --self-test
```

Run the complete retrospective suite (this can be computationally expensive):

```bash
node research/run-all.mjs --full pl5_5digit.csv
```

The Bayesian subset ensemble is implemented in `bayesian-subset-ensemble.mjs` and evaluated by `evaluate-bayesian-subset.mjs`. It is a sequential mixture of 31 proper full-joint subset experts plus a uniform expert. It is **not** a pure interaction decomposition; its results remain exploratory until full candidate-search correction, independent forecast reproduction, and prospective confirmation are complete.


## Hierarchical pure-interaction model

`pure-interaction-loglinear.mjs` implements a separate hierarchical log-linear model. For every non-empty subset of digit positions, it estimates the smoothed log marginal and applies the centering operator along every included axis. This removes all lower-order components, leaving a zero-sum pure interaction term for that exact subset. The five orders are combined additively in log space, with stronger predeclared shrinkage for higher orders, then normalized over all 100,000 outcomes. It is evaluated strictly prequentially in two disjoint 1,000-draw blocks by `evaluate-pure-interaction.mjs`. It remains exploratory until inferential multiplicity correction, independent full-vector reproduction and prospective confirmation pass.

Run its deterministic checks and evaluation:

```bash
node research/pure-interaction-loglinear.test.mjs
node research/evaluate-pure-interaction.mjs pl5_5digit.csv
```


### Scoring regression and synthetic recovery

The pure-interaction evaluator uses shared tested Brier primitives in
`pure-interaction-scoring.mjs`. Both Log-loss and multiclass Brier improvement
are defined as uniform-baseline loss minus candidate loss, so positive values
always mean improvement. Regression tests cover the sign, uniform identity,
and the Bayesian mixture's squared-norm identity. The model test also injects a
known 20% pairwise diagonal dependence into synthetic data and checks that the
full-joint estimator recovers that signal. These tests establish implementation
behavior under a controlled synthetic process, not predictive advantage on
the real lottery archive.

Run:
```bash
node research/pure-interaction-scoring.test.mjs
node research/pure-interaction-loglinear.test.mjs
```
