# Historical model-search register (reconstructed)

Status: PARTIAL / NOT EXHAUSTIVE  
Register date: 2026-11-30  
Purpose: conservative accounting of model families and search paths visible in retained conversation history. This is not proof that every item was implemented or tested.

## Evidence labels

- USER_REQUESTED: the user explicitly asked to study or include the method.
- ASSISTANT_PROPOSED: an assistant previously proposed the method or described it as part of a framework.
- IMPLEMENTATION_UNVERIFIED: prior conversation wording suggested implementation, but this register has no independently verified source-code commit, frozen prediction log, or reproducible run proving it.
- FORMALIZED_CURRENT: subsequently formalized in the locked IPF acceptance harness.

## Reconstructed search families

| Date | Family / variant | Evidence | Audit treatment |
|---|---|---|---|
| 2026-11-27 | Position-wise empirical frequency | USER_REQUESTED; ASSISTANT_PROPOSED | Count as a searched family; exact variants and weights unknown |
| 2026-11-27 | Rolling frequency windows: 10, 30, 60, 100, 180 draws | ASSISTANT_PROPOSED | Treat each window/weighting choice as a potential specification trial; exact tested variants unknown |
| 2026-11-27 | Omission / gap / maximum omission features | ASSISTANT_PROPOSED | Count as a searched feature family; formula and tuning history unknown |
| 2026-11-27 | Sum distribution, rolling mean/range, sum transitions and differences | USER_REQUESTED; ASSISTANT_PROPOSED | Count as a searched feature family; exact conditional models unknown |
| 2026-11-27 | Odd/even, high/low, repeats, duplicate patterns, adjacent-position relations | ASSISTANT_PROPOSED | Count as a searched feature family; exact filters and thresholds unknown |
| 2026-11-27 | Bayesian smoothing / hierarchical models | ASSISTANT_PROPOSED | Count as a candidate family; priors and hyperparameters unknown |
| 2026-11-27 | Maximum-entropy model | ASSISTANT_PROPOSED | Count as a candidate family; constraint set and fitting details unknown |
| 2026-11-27 | Markov / transition models | ASSISTANT_PROPOSED | Count as a candidate family; state definitions and order unknown |
| 2026-11-27 | Random-run / random-walk tests, chi-square, correlation tests | ASSISTANT_PROPOSED | Treat as diagnostics unless used to select predictors; selection use unknown |
| 2026-11-27 | Monte Carlo candidate generation / evaluation | ASSISTANT_PROPOSED | Count as a search procedure; simulation count and selection rule unknown |
| 2026-11-27 | Four-way comparison: random baseline; 180-draw frequency; 30/60 weighted frequency; frequency + omission + sum transition | ASSISTANT_PROPOSED | Explicit historical model-comparison family; claimed 120-train/60-test design was not independently verified here |
| 2026-11-28 | 30/60/90/180 position-frequency variants | ASSISTANT_PROPOSED | Count as potential distinct specifications |
| 2026-11-28 | Position omission / transition; adjacent-draw position transition | ASSISTANT_PROPOSED | Count as candidate families; exact definitions unknown |
| 2026-11-28 | Sum distribution / sum transition; inter-position dependence / combination constraints | ASSISTANT_PROPOSED | Count as candidate families; exact fitting and thresholds unknown |
| 2026-11-28 | Bayesian smoothing with fixed-weight fusion; uniform baseline | ASSISTANT_PROPOSED | Count as candidate / baseline variants; fixed weights and any tuning history unknown |
| 2026-11-28 | Eight-module architecture: data engine, sum dynamics, five-position movement, cross-position association, temporal structure, pattern recognition, model fusion, experimental validation | ASSISTANT_PROPOSED | Architecture proposal, not evidence of eight independently validated models |
| 2026-11-28 | Change-point detection, conditional probabilities, ablation experiments | ASSISTANT_PROPOSED | Count as proposed analytical/search paths; implementation unverified |
| 2026-11-29 to 2026-11-30 | Pairwise five-variable IPF: alpha=3000, 35 fixed sweeps, all 10 position pairs, uniform initialization, position marginals derived from joint distribution | FORMALIZED_CURRENT | One currently locked candidate; do not treat as the complete historical search space |
| 2026-11-29 to 2026-11-30 | Higher-order position dependence, full five-digit joint model, position/joint consistency checks, two disjoint 1000-draw OOS blocks, six tests per block and Holm correction | USER_REQUESTED; FORMALIZED_CURRENT in part | Acceptance requirements; historical implementation and prior variants remain incompletely documented |

## Important distinction: proposed vs. executed

Conversation history contains assistant descriptions of models and analyses, but does not establish that every listed method was actually coded, run, frozen, or evaluated out of sample. No missing metrics, parameter values, candidate lists, or trial counts are inferred here.

The earlier 120-train/60-test comparison is retained as a reported design, not accepted as validated evidence. Likewise, the currently locked IPF evaluator's 12-test Holm family only covers its declared five position metrics plus joint metric across two blocks; it does not correct for all historical model searches listed above.

## Unrecovered search history

The following remain unknown and must stay explicitly unknown until original artifacts are found:

1. Complete list of all model specifications actually run.
2. All tried parameter values, feature combinations, weighting schemes, thresholds, and candidate filters.
3. Number and order of manual/automated experiments and any discarded variants.
4. Every pre-draw frozen probability file and timestamp.
5. Exact historical training/test splits and all failed results.
6. Whether any nominal test periods were inspected repeatedly and then used to revise the model.
7. Full source-code and data-version hashes for earlier experiments.

## Conservative statistical disposition

- completeHistoricalCandidateRegistry = false.
- Do not claim global multiple-search correction is complete.
- Do not treat historical exploratory periods as confirmatory evidence.
- Do not promote any model or publish a statistically superior number based solely on this partial reconstruction.
- Preserve this register as a versioned audit trail. Add future trials prospectively before observing outcomes, with immutable model ID, code/data hash, parameters, prediction timestamp, and result.
