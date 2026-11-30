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
- Correct six simultaneous primary tests (five positions + joint) using Holm.
- Compare against the uniform 10%-per-position and uniform 1/100000 joint baselines.
- No parameter changes, model substitutions, selective date ranges, or post-result edits during locked evaluation.

## Unresolved — must be explicitly versioned before running confirmatory evaluation

1. The exact shrinkage target and the precise definition of alpha's contribution.
2. Construction of each of the 10 pairwise target tables, including whether counts are raw, smoothed, or otherwise transformed.
3. Initial joint distribution before IPF iteration 1.
4. Exact IPF update equation, update order across the 10 pairs, and whether each update rescales or replaces a marginal.
5. Treatment of zero cells, zero pairwise cells, numerical underflow, and normalization.
6. Bootstrap block length, number of resamples, random seed, and confidence level.
7. Exact calibration statistic/binning rule and the predeclared superiority test statistic.
8. The complete candidate-model registry and the penalty/correction for any model search performed before lock.

These are not cosmetic details: different choices define different statistical models. Until fixed in a versioned protocol, the joint model cannot be reproduced or fairly evaluated.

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
