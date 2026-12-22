# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Upcoming features and fixes

### Added

- `MultiSurveyJitter` extension for a separate jitter term per instrument in multi-survey fits, with `MultiSurveyJitter.from_source_data` and `MultiSurveyJitter.priors` helpers. `plot_rv` uses each instrument's own jitter for its error bars.
- `build_instrument_index` helper and `SourceData.instrument_index_by_type` for building the per-observation instrument index.
- New section in the RV tutorial on multi-survey jitter.
- `n_requested_samples` option on `RejectionSampler.run` and `run_with_samples`: draw the prior library in doubling chunks and stop once that many samples are accepted, like The Joker's `iterative_rejection_sample`.

## [0.2.0] - (XXXX-XX-XX)

## [0.1.0] - (XXXX-XX-XX)

- First release
