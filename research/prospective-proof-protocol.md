# Prospective proof protocol — continuous real-draw superiority

Status: **NOT STARTED — retrospective acceptance run is still running; no prospective forecasts have yet been frozen by this protocol.**

## Objective

Determine whether the locked five-position joint model produces probabilities that outperform the uniform-random lottery baseline on future, consecutive official draws. A hit or near-hit is not sufficient evidence by itself.

## Frozen model and forecast rule

- Model: `pl5-ipf-joint-v1`; alpha=3000; exactly 35 IPF sweeps; five positions; all ten pairwise interactions in lexicographic order.
- Training for draw t uses only verified official draws strictly before t.
- Position forecasts are the five marginals derived from the final 100,000-state joint distribution. They must never be separately substituted after fitting.
- Publish exactly one five-digit point forecast: MAP, `argmax_x P(x)`; ties resolve to the lexicographically smallest zero-padded string.
- Freeze the full 100,000-outcome probability vector (or a lossless reproducible representation), its SHA-256, five marginal vectors, top-ranked outcomes, data-through period, source-verification status, protocol hash, code commit, model version, and UTC timestamp before the draw.
- The frozen record is append-only. A forecast created after the draw, or without a verifiable pre-draw timestamp, is invalid and cannot enter the prospective test.

## Consecutive prospective sample

- Collect the next 2,000 consecutive eligible draws after the prospective start is formally declared.
- No skipped draws, selective dates, replacement forecasts, retroactive edits, or parameter/model changes in the confirmatory series.
- Split chronologically into two disjoint blocks of 1,000 draws. Both blocks must independently satisfy every predeclared gate.
- If a forecast or official result is missing or source-conflicted, stop the confirmatory series and document the gap; do not silently skip it or shift the block boundary.

## Primary endpoints and baselines

For each draw, score all five position distributions and the full joint distribution using proper scoring rules.

- Position baseline: uniform probability 0.1 for each digit at each position.
- Joint baseline: uniform probability 0.00001 for each of the 100,000 complete outcomes.
- Primary endpoints: five position-wise log-loss improvements and one joint log-loss improvement versus those baselines.
- Secondary descriptive metrics: multiclass Brier improvement, calibration, per-position top-digit hit rate, exact five-digit MAP hit count, and rank of the actual outcome in the frozen joint distribution.
- Exact-five-digit hits are not the sole or primary measure: with 100,000 equally likely outcomes, they are too sparse to establish calibrated probability superiority on their own.

## Statistical decision

- Compute paired per-draw log-loss differences against the fixed uniform baselines.
- In each 1,000-draw block, calculate circular moving-block bootstrap confidence intervals with block length 20, 2,000 resamples, seed 20261130, and 95% coverage.
- Apply one Holm correction across all 12 primary tests (six endpoints in each of two blocks).
- Each of the 12 Holm-adjusted p-values must be below 0.05, and each corresponding 95% improvement interval must have a lower bound above zero.
- Both blocks must pass. No averaging away a failed block.
- Interim dashboards may show descriptive cumulative scores but must not be used for efficacy claims, early stopping, threshold changes, or model tuning.

## Model development without contaminating proof

- The confirmatory v1 stream remains frozen for all 2,000 draws.
- Any new feature, parameter, model family, or selection rule is a separately versioned challenger and must be entered in the model-search registry before evaluation.
- Challenger exploration uses separate data/streams. It cannot replace, overwrite, or selectively supplement v1 forecasts.
- After a challenger is selected, it requires its own untouched prospective replication. A model change resets the prospective evidence for that new version.

## Data integrity and audit

- Prefer official China Sports Lottery result data and cross-check against an independent source.
- Preserve leading zeroes; validate period continuity, dates, five-digit format, and duplicate/missing records.
- Store source URLs/identifiers, retrieval time, raw-source hashes, parsed-data hash, forecast hash, protocol hash, and code commit.
- Keep every forecast, result, and score in immutable append-only records.
- If any source, timestamp, or probability integrity check fails, mark that draw invalid and stop the confirmatory sequence.

## Acceptance language

Until all gates pass, report **“prospective predictive advantage not established.”** If they pass, report the measured effect sizes and uncertainty; do not promise future wins or imply that a lottery outcome becomes deterministic.
