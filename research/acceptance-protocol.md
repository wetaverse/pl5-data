# PL5 model acceptance protocol (locked constraints + blockers)

Status: **BLOCKED — no publishable predictive model**.

This file separates user-fixed constraints from choices that have not been specified. A blocked item must not be silently filled in and then described as the original model.

## Fixed by the user

- IPF regularization parameter: alpha = 3000.
- IPF iterations: exactly 35.
- Five variables (the five ordered digit positions) and all 10 pairwise interactions.
- Produce a normalized full joint distribution over all 100,000 five-digit outcomes.
- Expanding-history / strictly prequential fitting: prediction for draw t may use only draws strictly earlier than t.
- Two disjoint chronological out-of-sample evaluation blocks, 1,000 draws each.
- Report joint and five position-wise Log-loss and multiclass Brier score; calibration; block-bootstrap confidence intervals.
- Correct all 24 simultaneous primary tests using Holm: five positional Log-loss, five positional Brier, joint Log-loss, and joint Brier in each of two blocks.
- Compare against the uniform 10%-per-position and uniform 1/100000 joint baselines.
- No parameter changes, model substitutions, selective date ranges, or post-result edits during locked evaluation.

## Frozen v1 implementation choices

- Pair target for each cell: (count + alpha/100) / (N + alpha), with alpha = 3000.
- Initial full joint distribution: uniform over 100,000 states.
- Execute exactly 35 full IPF sweeps (no early stopping), updating all constraints in fixed lexicographic order by multiplying each state by target[cell] / current[cell], then normalize. Record convergence diagnostics after the final sweep; convergence must not shorten the locked computation.
- Position forecasts are derived only by marginalizing the fitted joint distribution.
- Bootstrap: circular moving blocks of length 20, 2,000 resamples, fixed seed 20261130, percentile 95% intervals; the same deterministic resampling scheme is used for paired metrics.
- Holm correction is applied jointly to 24 Log-loss and Brier primary tests across both blocks. Calibration summaries are descriptive and are not substituted for proper-score tests.

## Remaining blockers

1. The complete historical candidate-model registry is unavailable; therefore a complete correction for prior model/data search cannot yet be calculated.
2. Archived retrospective blocks do not replace an untouched prospective replication.
3. An independent reproduction of the locked 2,000-draw results is still required.
4. Calibration methodology needs a separately versioned predeclared inferential rule before calibration can be treated as a confirmatory endpoint.

These are not cosmetic details: different choices define different statistical models. Until fixed in a versioned protocol, the joint model cannot be reproduced or fairly evaluated.

## Prequential ensemble rules

- Model forecasts for draw t must be frozen before draw t is observed.
- Ensemble weights for draw t may use only realized losses from draws strictly earlier than t; the current draw's loss and all future losses are excluded by construction.
- Model registries in forecast and loss-history inputs must match exactly. Missing history is an error, not a reason to silently substitute equal weights.
- The blended 100,000-outcome joint distribution is normalized and all position probabilities are derived from that joint distribution.
- Dynamic weighting is only a candidate mechanism. It earns no acceptance credit unless it beats the uniform baseline and fixed-weight alternatives on untouched outer periods under the same pre-registered tests.

## Nested model-family selection

- Every candidate family and hyperparameter combination must be registered before the relevant evaluation interval is opened.
- Use chronological inner folds to select the candidate; the outer test interval is evaluated exactly once after selection.
- Candidate fits may use only each fold's training prefix. Inner validation outcomes may rank candidates but may not be used to refit the same fold.
- Reject duplicate candidate definitions, empty folds, chronology violations, and any inner validation interval crossing the outer test boundary.
- Report the complete inner ranking and the selected candidate's outer loss. Do not describe the best inner score as an out-of-sample result.
- Pool inner-fold mean losses by held-out observation count; unequal fold lengths must not receive equal weight. Record each fold's validation size and the total used in the selection score.
- Higher interaction order is not a prior preference: compare orders 2 through 5 on identical folds and retain complexity only when outer performance supports it.

## Evaluation safeguards

- Freeze protocol hash, data hash, code commit, and all forecast probabilities before each draw.
- Preserve leading zeroes; validate period order, duplicate/missing periods, dates, and five-digit format.
- Fail closed on source conflicts, incomplete history, missing forecasts, non-finite probabilities, or probability sums outside tolerance.
- Never backfill a missing historical forecast using later observations.
- Keep exploratory diagnostics separate from confirmatory test results.
- Report every prespecified block and every failed test; no cherry-picking.
- A model is not accepted merely because one metric or one block improves.
- Do not publish a preferred five-digit number unless all predeclared acceptance gates pass.

## Current state

The source data repository is an ingest/archive project, not evidence of predictive skill. Its current CSV must be refreshed and source-checked before a new 180-draw descriptive report. A third-party mirror is not an official source.

No model acceptance score or predictive advantage is claimed by this document.


## Prospective ledger integrity limits

- Each forecast entry must be strictly chronological, frozen before its declared draw time, and based on a CSV whose final period precedes the forecast period.
- Forecast vectors contain exactly 100,000 finite, nonnegative probabilities summing to one; the ledger binds the forecast bytes, input data, model source, and previous entry hash.
- The local machine clock is not an independent trusted timestamp authority. A hash chain detects later edits but does not, by itself, prove that an entry existed at the claimed wall-clock time.
- Confirmatory prospective evidence therefore requires an externally timestamped immutable publication (for example, a public repository commit or trusted timestamp receipt) created before the draw. The local ledger is a necessary audit trail, not sufficient proof of prospective freezing.
- Outcomes must be joined only after the draw and must never overwrite forecast entries. Missing or late forecasts count as failures; they are not silently dropped.


## Three-strike model-family switching rule

- Count only completed, pre-registered, independent confirmatory evaluations for the same candidate family. A run must have a unique immutable run identifier and a recorded PASS or FAIL result.
- Engineering unit-test failures, incomplete runs, infrastructure failures, and exploratory experiments do not count as confirmatory failures.
- Three consecutive completed confirmatory FAIL results retire that candidate family. Do not continue local parameter tweaks on the same failed hypothesis; register a materially different model class and a new protocol before testing it.
- A completed PASS resets the consecutive-failure streak. Incomplete runs do not reset or increment it.
- Preserve all prior results; switching model classes never deletes failed evidence or changes the locked evaluation blocks.


## Alternative research route: exchangeability and dependence audit

The first complete locked higher-order evaluation found orders 2–5 and the dynamic ensemble did not beat the uniform joint baseline in both 1,000-draw blocks; the full 24-test Holm family and dynamic-vs-best-single gate also failed. This is evidence against continuing to tune the same family as though a forecasting edge were already present.

Before proposing another predictive family, run a separate diagnostic route that tests the prerequisites for learnability: within-draw positional association and same-position temporal dependence at lags 1 and 2. Use marginal-preserving permutations, deterministic seeds, and a single Holm correction over the complete 20-test family. These tests are diagnostic only; a detected association is not itself a predictive advantage. A non-significant result does not prove independence. No model is promoted on the basis of this audit; any subsequent candidate requires a newly registered untouched outer evaluation.
