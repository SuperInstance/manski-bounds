# Changelog

## 0.1.2 — 2026-12-29

Patch release fixing three findings from an outside review of the
published crate (`causal-uq-lab` FINDINGS, 2026-12-29/30). Additive
API only: no public signature changed, no dependency added, no
`unsafe`, MIT.

- **F1 (correctness) — support-clamped sensitivity sweep.** Added
  `ate_sensitivity_bounded(mean_treated, mean_untreated, p_treated,
  y_lo, y_hi, deltas)`: every row is the bias-model band
  `naive ± delta` intersected with the assumption-free ATE bounds
  (`ate_worst_case`), so no row can report an impossible ATE. The
  binary-outcome sweep that printed `+1.0076` at `delta = 0.75`
  now returns the worst-case interval (inside `[-1, 1]`), and rows
  widen monotonically with `delta`.
  `ate_sensitivity` is unchanged numerically and still returns the
  raw bias-model band: its signature carries no outcome support, so
  there is no sound way to clamp it. Its rustdoc now says exactly
  that and points at the bounded variant.
- **F3 (information) — joint refutation as a first-class result.**
  Added `AssumptionCheck` and `ate_mtr_mts_checked(...)`: when the
  MTR and MTS identified sets do not overlap (the joint LP is
  infeasible) the result is `AssumptionCheck::Refuted { mtr, mts }`
  instead of a fallback interval, carrying each assumption's own
  interval so the conflict is visible. `Estimate` is not
  `#[non_exhaustive]`, so no variant was added to it — the legacy
  `ate_mtr_mts` keeps its behaviour (refutation collapsed into
  `Unidentified(worst case)`) and its rustdoc now says so.
- **F2 (by design) — documented classification convention.** The ATE
  estimators classify against `2·(y_hi − y_lo)`, the width of the
  trivial ATE range `[y_lo − y_hi, y_hi − y_lo]`, so an identified
  ATE bound is always `Point` or `Bounded`. The threshold is
  unchanged — it is a contract, now stated in the rustdoc and the
  README and pinned by a test. `Unidentified` is the single-mean
  estimators' arm; from an ATE estimator it means "refuted, worst
  case reported instead".

## 0.1.0 — 2026-12-27

Initial release. Built overnight in response to the SuperInstance
scouting report (`synergy-brainstorming/SCOUTING.md`, 2026-12-27),
which found certificates and honesty — checkable claims about
convergence, generation and estimation — missing from the Rust
ecosystem. Zero dependencies, MIT.
