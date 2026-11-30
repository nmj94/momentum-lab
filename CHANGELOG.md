# Changelog

All notable changes are documented here. The project follows semantic versioning
for its public Python API and run/checkpoint schema.

## [0.20.0] - 2026-11-30

### Strategy library expansion (38 strategies) and numerical/signal audit fixes

- Add 12 causal strategies in `momentum_lab.extra_strategies` (`kama`, `keltner`,
  `hma`, `ichimoku`, `parabolic_sar`, `adx_dmi`, `chandelier`, `tsi`, `sharpe_mom`,
  `kalman_trend`, `ml_hist_gbdt`, `trend_pullback`) with strict prefix-invariance,
  flat-price safety, parameter coherence guards, and OpenMP thread bounding.
- Fix flat-price neutral defaults (`RSI = 50.0`, `bb_pos = 0.5`, `zscore = 0.0`)
  across `data.py`, `indicators.py`, and `strategies.py`; lag `Bollinger` channel
  statistics by 1 bar; enforce directional `RSI` hysteresis and `ZScore` single-bar
  gap exits; prune incoherent `Donchian` `exit_period > period` combinations.
- Forward full OHLCV inputs in `_MLBase._prepare_data`, guard `MLKNN` initial sample
  counts, seed `MLAda` base trees deterministically, add missing-`libomp` fallback
  for `MLXGB`, preserve bearish vote cancellation in long-only `Ensemble`, prevent
  `RegimeAware` crisis short leaks when `bearish_mode="cash"`, and fix negative
  baseline `pct_degrade` sign inversion in `robustness_check`.

Compatibility: all frozen accounting, portfolio, turnover, and sealed-study ledgers
are unchanged.

## [0.19.0] - 2026-09-07

### Portfolio turnover budgets and partial execution audit

- Add optional `max_turnover` to the portfolio Python API and fixed-rule/study
  recipes. Limit gross buys plus sells / pre-trade NAV per instruction; scale
  all legs together, charge filled notional only and immediately expire remainders.
- Apply the same limit to both accounts, retain funding/holdings consistency and
  label budgeted comparisons. Do not retry a partially filled buy-and-hold entry.
- Export requested/filled/unfilled diagnostics, signed per-asset requests and
  expired amounts for both books; add execution metrics to JSON/Markdown/HTML.
- Bind the budget into registered protocols, withhold test diagnostics until
  reveal and clear all execution flows at the test anchor while carrying holdings.
- Add eight independent exact-rational frozen ledgers and `portfolio benchmark
  --turnover`, funding/causality/boundary tests, cross-platform CI and installed
  portfolio/study lifecycle checks with constrained execution.

Compatibility: portfolio engine schema 2; default `null` preserves all 24 legacy
frozen ledgers. Other engine/data/registry schemas are unchanged. New return frames,
CSV artifacts and summary metrics are additive. Old source/version-locked research
requires its original environment. A budget is not verified market liquidity and
may prevent reaching target caps or completing membership/cash exits. See [TURNOVER.md](TURNOVER.md).

## [0.18.0] - 2026-09-06

### Read-only offline data and portfolio preflight

- Add `preflight_dataset`, `preflight_portfolio`, `write_preflight_report` and
  `data check` / `portfolio preflight` CLI commands. Verify full input bytes/rows,
  diagnose date gaps and compare portfolio declarations without strategy scoring,
  network/cache access, registry writes or research reservations.
- Add strict user-declared session calendars with bounded parsing, explicit coverage,
  raw/canonical hashes and missing/unexpected date diagnostics. Unspecified exchange
  calendars remain unknown; continuous calendars require every day.
- Report every invalid asset, alignment/convention conflict, minimum-history failure,
  possible duplicated CSV and optional membership error without echoing raw price
  parsing failures. Keep bounded date samples and deterministic, portable report hashes.
- Publish optional JSON/Markdown only to new directories. Distinguish passed (0),
  review-warning (1) and error (2) CLI results. Add privacy, no-write, invalid-input,
  resource-bound, interruption, cross-platform and installed-core regressions.

Compatibility: additive preflight/report schema 1 and session-calendar schema 1.
Accounting, engine schema 6, cache schema 2, dataset schema 1, portfolio/research
governance and all 24 frozen ledgers are unchanged. Old source/version-locked
research needs its original environment; reports are not migration or reveal
authorization. No licensed historical data or verified point-in-time evidence is
bundled. See [PREFLIGHT.md](PREFLIGHT.md).

## [0.17.0] - 2026-09-05

### Accounting, cache and statistical correctness

- Replace weight-only single-asset state with a self-financing currency ledger.
  Solve trades against post-cost NAV, then apply participation limits to actual
  notional so reported positions, fees, turnover and holdings reconcile.
- Treat dated annual rates as effective at their timestamps and integrate them
  piecewise over ACT/365.25 gaps. Replace the Sortino denominator with the
  full-sample lower partial second moment around the per-period risk-free target.
- Replace extrema-based market-data cache coverage with hash-bound request scope.
  Refresh one complete union window and never splice adjusted-price snapshots
  from different provider responses.
- Canonically order search candidates and ties independently of worker arrival
  and `top_n`. Use average out-of-sample ranks divided by `N + 1` for the
  fold-score PBO diagnostic, and report fully degenerate comparisons unavailable.
- Add six focused audit regressions, including an independent Fraction ledger
  oracle, and activate reviewed v2 expected ledgers while retaining every v1 file.

Compatibility: package 0.17.0 uses engine/checkpoint schema 6 and cache schema 2.
Prior registered studies remain source/version locked and require their original
environment; start a new run and study after upgrading. Cache v1 is safely
refreshed. Portfolio, study, run-state, registry and backup schemas are unchanged.

## [0.16.0] - 2026-09-04

### Private run/registry recovery bundles

- Add `create_backup`, `inspect_backup`, `restore_backup`, `BackupError` and
  `momentum-lab backup create/inspect/restore`. Export and restore require explicit
  acknowledgement of unencrypted sensitive contents, including the entire shared
  registry rather than a history-filtered subset.
- Acquire existing whole-run ownership without creating/resetting operational
  state. Preserve completed, failed and interrupted attempts, full output files,
  legacy backup sets and nested notes. Require original registry identity/config;
  completed artifacts must match their existing completion receipt.
- Snapshot SQLite databases using the online backup API, including committed
  WAL contents, retaining all registry tables/cache links. Do not copy SQLite
  sidecars as ordinary files, checkpoint sources or rebuild database schemas.
- Add a versioned, bounded stored-ZIP format, per-file SHA-256/size receipts and
  optional independently recorded archive SHA-256 verification. Reject traversal,
  native filename collisions, links, orphan sidecars, duplicate/unlisted members,
  malformed metadata, compressed/encrypted members and oversized directories.
- Publish archives exclusively and restore only to new inactive directories after
  private staging verification. Commit a completion marker last; interrupted
  restore destinations are retained without a marker and never overwritten.
- Add fault/concurrency/WAL/privacy regressions, Linux/macOS/Windows CI coverage
  and installed-core CLI recovery checks for all three research workflows.

Compatibility: backup schema 1 is separate; accounting, engine/checkpoint schema
5, run-state schema 1, research registries, dependencies and all 24 frozen ledgers
are unchanged. Old version-locked research still requires its original environment.
Tracked v0.15 outputs can be archived without resuming; older untracked outputs
are not retroactively certified. External data/software, portable protocol rebinding,
registry merging and active in-place restore are not added. See [BACKUPS.md](BACKUPS.md).

## [0.15.0] - 2026-09-04

### Run ownership, score-free status and completion receipts

- Add non-blocking, whole-coordinator local OS ownership for single-asset
  search, exploratory portfolios and registered portfolio studies. Preserve a
  stable lock file, resolve native filesystem path aliases, reject linked control
  files and close inherited POSIX descriptors without unlocking the parent.
- Store attempts in a separate, failure-atomically initialized SQLite journal.
  Record stages, completion/failure/interruption and exception class only; keep
  research access records and cached results in their existing registries.
- Add public `inspect_run`, `RunBusyError`, `RunStateError` and score-free
  `momentum-lab runs status/history` commands. Detect abandoned running attempts
  through OS lock availability, not PID reuse, timeouts or destructive unlocks.
- Publish completion receipts after exports, with bounded filename manifests,
  file sizes and streaming SHA-256 checks. Explicit `--verify` reports missing or
  changed files without parsing scores or changing historical completion.
- Preserve rejected-preflight history and distinguish crash detection time from
  an unknown finish time. Recovery guidance retains exposure history, original
  resume contracts and explicit reveal/reuse consent; no automatic retry is added.
- Add real process-death, fork/thread contention, corruption, path-alias,
  read-only and three-workflow regressions; macOS/Windows CI and installed
  core-wheel ownership/status checks complement the Linux Python matrix.

Compatibility: run-state schema 1 is new and separate. Engine/checkpoint schema
5, research registry and portfolio schemas, dependencies and all 24 frozen
accounting references are unchanged. Old outputs remain untracked until a valid
new-version invocation; source/version-locked research still needs its original
environment. Upgrade with new runs/protocols. Local ownership is not distributed
locking, a directory transaction or tamper-proof custody. See [RUNS.md](RUNS.md).

## [0.14.1] - 2026-09-03

### Bug and research-integrity audit

- Give symbolic Yahoo tickers collision-free, uppercase cache identities;
  ambiguous legacy symbol caches are not reused or deleted. Round-trip CSV
  floats exactly, reject invalid metadata/volume/session dates, and preserve
  exchange-local daily labels when removing provider timezones.
- Preserve actual constant and single-observation gains/losses and treat
  bankruptcy as absorbing. Reject non-finite/non-real observations and numeric
  overflow; keep finite legacy undefined-ratio sentinels, but exclude undefined
  Sharpe from candidate selection and parameter-sensitivity scores.
- Use the selected execution-price column in sensitivity analysis, including
  next-open studies, without changing signal lag or development-only bounds.
- Fail closed on resume without the original configuration; archive the full
  prior legacy artifact set before a replacement run, retaining configuration,
  journals and reports together and removing stale current-output filenames.
- Atomically pin the first completed single-asset reveal independently of claim
  order, retaining old registry identity/schema/history and read-only behavior.
  Reject malformed, non-finite or oversized protocol/selection/summary objects.
- Use exclusive same-directory temporary files for cache and search exports,
  preserving the previous file on write/replace failure and avoiding same-process
  writer collisions. This does not add a whole-run transaction or coordinator lock.
- Reject ambiguous/oversized JSON configs, non-finite numbers (including exponent
  overflow), invalid search controls, invalid volatility targets and non-real
  schedules. CLI validation errors return actionable usage errors, not tracebacks.
- Add independent reproductions and regression coverage, enforce `uv.lock` in
  CI environment/test commands, and correct the outdated supported-version policy.

Compatibility: engine/checkpoint schema 5, base registry/user-version 1, portfolio
schemas and all 24 frozen accounting references are unchanged. Edge-case metrics
and the corrected next-open sensitivity output intentionally differ. Existing
source/version-locked runs need their original environment; upgrade with new
runs/protocols instead of bypassing checks. See [AUDIT_2026-09-03.md](AUDIT_2026-09-03.md)
for findings, validation evidence, migration cautions and remaining limitations.

## [0.14.0] - 2026-08-30

### Declared historical membership and registered portfolio studies

- Added strict, bounded membership manifests with known/effective dates,
  duplicate/conflict/redundancy checks, source/license/coverage declarations,
  raw and normalized SHA-256 provenance, and causal boolean eligibility.
- Membership changes force next-close signals between normal schedule dates;
  ineligible scores are masked. The matched-clock comparison portfolio also
  respects membership, with capped equal-weight rebalancing and residual cash.
  No-manifest portfolio signals and buy-and-hold behavior remain unchanged.
- Added `PortfolioStudyConfig`, `run_portfolio_study`, `PortfolioStudyRegistry`
  and `momentum-lab portfolio study` development/status/list/reveal commands.
  Freeze rule/data/membership/software before development; pass only copied
  development prefixes and sanitized rules to the evaluator before consent.
- Atomically reserve every candidate asset's test exposure in the existing
  shared registry, including inactive assets. One overlap blocks a fresh group
  claim. Preserve failed/interrupted history; explicit acknowledged reuse is
  labelled, never described as virgin OOS evidence.
- Carry cash, holdings and pending instructions across the test boundary.
  Export a prior-close anchor, include the first test return, exclude development
  fees from test totals and disclose both accounts' separate starting NAVs.
- Pin the first completed summary atomically, including out-of-order concurrent
  completion. Explicit replays validate frozen inputs and cached group integrity,
  log every asset and return summaries/reports without recomputing CSV books.
- Added two independently generated frozen membership/boundary ledgers, strict
  contract/causality/accounting/concurrency/interruption tests, clean core-wheel
  lifecycle CI, synthetic examples and English/Chinese documentation.
- Cross-Python oracle reconstruction permits at most eight ULPs only for
  derived Sharpe/volatility (stdlib rounding differs on Python 3.10); inputs,
  complete books, frozen hashes and production regression tolerances are unchanged.

Compatibility: single-asset engine/checkpoint schema 5, portfolio book schema 1,
base registry/user-version 1 and the 16 + 6 existing frozen cases are unchanged.
Portfolio registry tables and study/membership contracts have separate schema 1.
Older source/version-locked runs still need their original environment; upgrading
requires new runs/protocols, not silent resume. The coordinator reads/hashes raw
input files; sealing is a local workflow boundary, not encrypted custody.

Not included: independently verified historical membership, unbalanced IPO or
delisting histories, missing-price/halts settlement, portfolio parameter search,
selection-adjusted inference or live trading. Complete positive aligned prices
remain required outside membership; no missing quote or recovery value is invented.

## [0.13.0] - 2026-08-30

### Cross-sectional portfolios and shared-cash research

- Added fixed-rule multi-asset `PortfolioConfig` / `run_portfolio` APIs and
  `momentum-lab portfolio`: 2–64 strict offline datasets, identical sessions and
  currency/calendar/annualization/adjustment declarations, bounded work, and no
  implicit alignment, filling or online fallback.
- Added causal relative-momentum scores with optional skip-recent window and
  absolute filter, stable ticker tie-breaking, daily/weekly/monthly signals,
  top-k cash slots and per-rebalance target caps.
- Added a separate self-financing long-only portfolio book with delayed close
  fills, drift between instructions, shared cash, explicit paid two-sided costs
  and effective annual ACT/365 cash interest. No leverage, FX or broker orders.
- Added matched-warm-up equal-weight buy-and-hold comparison, complete CSV
  ledgers, final-vs-signal allocations, version/data/source/environment contracts
  and self-contained HTML/Markdown reports with methodological limitations.
- Require invocation-only whole-history acknowledgement; durably reserve every
  asset/date as development exposure before scoring. Failed/interrupted runs
  retain recorded history, never overwrite outputs and have no completion marker.
- Added six SHA-256-locked complete portfolio reference cases generated by an
  independent Fraction/algebraic oracle, causality/accounting/governance tests,
  Python 3.10–3.13 regression CI, a core-wheel lifecycle smoke, configuration
  example, bilingual quick starts and `PORTFOLIOS.md`.

Comparability: the new portfolio engine uses its own schema 1 and effective
ACT/365 cash compounding; the existing single-asset engine/checkpoint schema 5,
simple ACT/365.25 cash convention, registry schema 1 and sixteen frozen cases
are unchanged. Portfolio results are exploratory full-history simulations,
not fresh OOS evidence. This release does not add portfolio parameter search,
point-in-time constituents, portfolio liquidity/partial fills or live trading.
Existing source/version-locked single-asset resumes still require the original
software environment; use a new run for a changed source/version.

## [0.12.0] - 2026-08-30

### Offline datasets and source provenance

- Added `data import`, `data inspect`, `--dataset`, `import_dataset` and
  `load_dataset` for daily user-supplied CSV research, with no network fallback.
- Preserve original bytes; reject missing/extra columns, malformed rows,
  duplicate/unsorted/intraday dates, invalid prices/volume, changed hashes,
  unsupported manifests, path escapes and CSV symlinks. Imports never overwrite
  existing output directories. All rows are validated before range slicing.
- Record explicit source, usage terms, currency, calendar and price-adjustment
  declarations. Calendar annualization applies consistently to features and
  evaluation; conflicting overrides fail. Unadjusted/split-only series warn
  that corporate actions/distributions are not reconstructed.
- Bind original bytes and declarations into study/resume contracts while
  allowing relocation of unchanged snapshots. Config-file dataset paths resolve
  relative to their JSON file. Reports and returned results expose provenance.
- Preserve development-only candidate isolation, sealed study/reveal semantics
  and ticker/date observation history across local data sources.
- Add frozen synthetic CSV validation, malformed-input/provenance/resume tests,
  bilingual quick starts and an installed-wheel offline lifecycle CI smoke.

No accounting, ranking or uncertainty method changes; engine schema 5, registry
schema 1 and frozen accounting/statistical references remain unchanged. New
source/provenance/version identity requires fresh runs when upgrading. Source
and license declarations are not verified rights, data-quality certification,
point-in-time evidence or tamper-proof custody. See `DATASETS.md`.

## [0.11.0] - 2026-08-30

### Research registration and test-access audit

- Added `--study-id` protocols that bind data, candidate grids, evaluation rules
  and numerical/source identity before candidate work, then freeze the winner.
- Registered searches withhold test evaluation/results until a separate explicit
  reveal. Reveal/reuse acknowledgement is invocation-only, not JSON-configurable.
- Added a shared SQLite observation registry independent of run/result directories;
  overlap checks ignore data hashes/run IDs and include prior development ranges.
- Reserved possible exposure durably before full-data evaluation. Concurrent
  claims are serialized, interrupted attempts remain recorded, and repeated
  evaluations require an explicit acknowledgement and recorded reason.
- Cached completed reveals preserve their original evaluation timestamp; repeat
  views are logged and labelled previously revealed, never another first test.
- Added score-free study list/status/history commands and idempotent legacy
  artifact import. Old files are not rewritten and unknown history is not certified.
- Added report access-audit sections and defensive test-field masking. Legacy
  automatic evaluation stays available, with recorded access and history warnings.
- Restricted parameter-sensitivity data/bounds to development observations.
- Added governance tests and an offline installed-wheel lifecycle smoke in CI.

Registry schema 1 is local accident-prevention/audit infrastructure, not encrypted
or tamper-proof custody. Candidate ranking, engine schema 5, accounting ledgers
and frozen statistical references are unchanged. New registry identity fields
make old checkpoint migration explicit; see `GOVERNANCE.md`.

## [0.10.0] - 2026-08-30

### Conditional return uncertainty

- Added paired circular moving-block percentile intervals for unrounded Sharpe,
  arithmetic annualized mean return, buy-and-hold statistics and annualized
  mean excess return. Both series share every resampling index.
- Final selected-strategy validation and test windows are diagnosed separately
  using existing net-return ledgers, without refitting, replaying trades,
  reselecting candidates or joining the two windows.
- Added recorded PCG64 seeds, block lengths, confidence levels, return-snapshot
  hashes, sample counts, valid-replicate counts and explicit unavailable states.
  Short samples, near-zero variance, degenerate draws and work-budget limits
  never produce fabricated intervals or silently discard observations/draws.
- Added bounded batches and a 50-million-drawn-cell work limit, validated before
  resampling. Bootstrap options are CLI/configurable and resume-locked.
- Added Markdown/HTML uncertainty sections alongside the existing analytic
  Sharpe interval, with explicit post-selection and stationarity limitations.
- Added a frozen correlated-return reference computed by an independent scalar
  oracle, paired/index/causality/configuration tests and a clean-wheel API smoke.

Existing candidate ranking, multiple-testing penalties, backtest accounting,
the 16 frozen software benchmarks and engine/checkpoint schema 5 are unchanged.
These conditional intervals do not correct strategy selection bias or repeated
holdout access and do not establish historical or future profitability.

## [0.9.0] - 2026-08-30

### Frozen regressions and experiment comparison

- Added the offline `momentum-lab benchmark` command and Python benchmark API.
  Four frozen, project-created synthetic OHLCV fixtures exercise weekday/daily
  calendars, trends/reversals, jumps, short insolvency, borrow restrictions,
  zero-volume bars, and partial fills across cash, buy-and-hold, MA cross and
  fixed TSMOM cases. These are software tests, not historical investment evidence.
- Locked input bytes with SHA-256 and bound all parameters, annualization,
  cache settings and execution assumptions to a versioned contract hash.
- Shipped complete reviewed reference ledgers from accounting engine schema 5.
  Fixed numerical tolerances compare every metric and every bar of targets,
  positions, returns, equity, turnover, costs, participation and constraints.
  Better returns are changes too; incomplete or incompatible inputs fail closed.
- Added portable JSON snapshots, machine-readable differences and Markdown
  reports with current/reference source identities and runtime environments.
  New output directories and atomic file writes preserve earlier artifacts.
- Added fresh-cache repeatability checks, wall-time/tracemalloc observations
  and opt-in resource ratio gates. Memory is traced allocation, not process RSS.
- Added frozen-suite gates and downloadable reports to all four CI Python
  versions, plus fixture verification from a clean installed wheel outside the
  source checkout. No strategy, selection or accounting semantics changed;
  the existing search engine/checkpoint schema remains 5.

## [0.8.0] - 2026-08-29

### Scale-aware search

- Added deterministic Successive Halving with configurable per-strategy
  candidate budgets, reduction factor, and increasing validation prefixes.
  Partial-resource rows never enter final selection; only the full-development
  survivors are promoted to the canonical result table.
- Counts every staged evaluation in the Deflated-Sharpe multiple-testing
  hurdle and estimates candidate-score dispersion from the equal-resource
  initial stage, rather than pretending only the final survivors were tried.
- Added transactional SQLite stage journaling, deterministic resume, and a
  `search_stages.csv` audit trail with resource and advancement decisions.
- Candidate processes now receive development observations only. Test prices,
  boundaries, and metrics remain sealed until one final candidate is selected.

### Computation reuse

- Added a bounded per-process indicator DAG shared across strategies, including
  returns, SMA/EMA/WMA/DEMA, volatility, RSI, channels, ATR, ADX, and dependent
  nodes. A zero-sized cache preserves the uncached execution path.
- Added staged-search and indicator-cache diagnostics to JSON, Markdown, and
  HTML reports, plus CLI and `SearchConfig` controls.
- Advanced the research engine schema to 5 and package version to 0.8.0.

## [0.7.0] - 2026-08-29

### Market realism

- Added quoted bid/ask spread, nonlinear participation-based impact, bar-volume
  capacity limits with partial fills, starting NAV, and per-rebalance minimum
  fees. Legacy cost behavior remains the default until these inputs are enabled.
- Added time-varying cash, financing, financing-spread, borrow-fee, and
  collateral-rebate schedules to the Python backtest API. Schedules are
  forward-filled from known observations only.
- Added dated borrow-availability controls. Unavailable borrow blocks new short
  targets and requests an orderly cover, subject to the same liquidity limit.
- Exposed requested versus filled turnover, actual filled positions,
  transaction costs, participation, capacity constraints, and borrow blocks in
  backtest output. Search selection now measures actual filled exposure.

### Research outputs

- Added self-contained `report.md` and `report.html` files with validation,
  sealed-test and benchmark evidence, selection diagnostics, parameter
  sensitivity, and complete execution assumptions.
- Added CLI and `SearchConfig` controls for the new execution model, and locked
  every result-affecting field into resume compatibility.
- Advanced the accounting engine schema to 4 and package version to 0.7.0.

## [0.6.0] - 2026-08-29

### Research integrity

- Withheld the sealed test boundary from all candidate workers and removed test
  columns from checkpoints and validation-ranked outputs.
- Added temporal validation folds, expanding walk-forward selection replay,
  Deflated Sharpe selection, analytic Sharpe intervals, CSCV/PBO diagnostics,
  and minimum evidence gates.
- Replaced lexicographic quick sampling with a deterministic Latin-hypercube
  design and reused base signals across smoothing variants.

### Accounting and data correctness

- Made bankruptcy absorbing and added drift-aware target-weight rebalancing.
- Accrued financing by elapsed calendar days and separated short cash,
  collateral rebates, financing, and borrow fees.
- Added explicit same-close, next-close, next-open, and delayed-close models.
- Preserved one continuous ledger across train/validation/test boundaries.
- Restored ML predictions on the forward-label-unknown tail.
- Added strict OHLC invariants and persistent late-listing cache metadata.

### Reproducibility and operations

- Replaced CSV as the canonical resume checkpoint with transactional SQLite;
  CSV and JSON artifacts are now atomic exports.
- Recorded the dependency lock hash and Python/data-science runtime versions;
  source identity, rather than an incidental Git commit SHA, controls resume.
- Added typed provider-unavailability errors and weekly provider-contract CI.
- Raised the aggregate coverage gate from 75% to 78%.

## [0.5.0] - 2026-08-29

### Changed

- Renamed the distribution to `momentum-research-lab` because the old PyPI name
  belongs to an unrelated project; import and CLI names remain unchanged.
- Made quick, non-ML, streamed searches the safe default.
- Removed risk sizing from the alpha parameter grid and changed the default
  risk-free hurdle to zero.
- Increased ML grid warm-up windows to 252/504/756 observations.
- Moved scikit-learn and XGBoost behind optional extras.
- Reframed the old robustness grade as local parameter sensitivity.

### Fixed

- Enforced the final leverage cap after all strategy-level transformations.
- Applied financing only to exposure above 1x and credited explicit cash returns.
- Included first-bar entry costs in maximum drawdown.
- Converted inclusive public end dates to yfinance's exclusive end convention.
- Inferred 365 periods for common crypto pairs and 252 otherwise.
- Added bounded download retries, atomic cache writes, and a user cache location.
- Made checkpoint columns fixed and resume compatibility source/schema aware,
  including a package-source fingerprint outside clean Git checkouts.
- Added benchmark metrics, error counts, and `summary.json` to run outputs.
- Rejected invalid KNN sample/neighbor configurations before execution.

### Validation

- Added regression tests for leverage, financing, cash, drawdown, inclusive
  dates, annualization, checkpoint schema, source-locked resume, safe defaults,
  dependency separation, and KNN grids.
- Added Python 3.13, wheel-install smoke testing, and a 75% coverage CI floor.

## [0.4.0] - 2026-08-27

- Config-driven resumable runs, data snapshot hashes, streamed checkpoints, and
  the original local parameter-perturbation report.
