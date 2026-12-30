# manski-bounds

**Partial identification for Rust.** When the data do not
point-identify the answer, return the interval they *do* identify —
and price every assumption by the width it buys.

```toml
[dependencies]
manski-bounds = "0.1"
```

## Why this exists

Most causal software returns a point estimate ± standard error. The
standard error prices sampling noise around an answer the
*assumptions* selected. With missing outcomes or self-selected
treatment, identification — not sampling — is the binding
constraint, and a tight confidence interval around an assumption is
false precision. Manski's partial identification programme (1990,
2003) replaces the point with the identified set. The 2026-12-27
SuperInstance scouting report (`synergy-brainstorming/SCOUTING.md`)
found essentially nothing here in Rust: `partial-identification` and
`imprecise-probability` searches return one irrelevant crate each;
`conformal-prediction` answers a different question (coverage, not
identification).

## Quick start

```rust
use manski_bounds::{ate_worst_case, Estimate};

// Training programme, earnings in [0, 100]k, 40% treated,
// mean earnings 60 treated / 45 untreated. Naive difference: +15.
match ate_worst_case(60.0, 45.0, 0.4, 0.0, 100.0) {
    Estimate::Bounded(b) => {
        assert!((b.lo - (-43.0)).abs() < 1e-9);
        assert!((b.hi - 57.0).abs() < 1e-9);
        assert!(!b.sign_identified()); // data alone don't sign it
    }
    _ => unreachable!(),
}
```

The worst-case ATE interval always has width exactly `y_hi − y_lo`,
at any sample size. That sentence is the reason this crate exists.

## What is computed

- `mean_missing_data` — bounds on a mean with non-response;
  width `(1−p)·support`, missingness priced exactly.
- `ate_worst_case` — Manski no-assumption ATE bounds.
- `ate_mtr` — monotone treatment response (`Y1 ≥ Y0`): signs the
  lower bound at 0.
- `ate_mts` — monotone treatment selection (positive selection):
  caps the ATE at the naive difference, which becomes an upper
  bound rather than an estimate.
- `ate_mtr_mts` — the Manski–Pepper combination, here `[0, 15]`.
- `ate_mtr_mts_checked` — the same assumption set, but a *jointly
  refuted* pair (MTR ∩ MTS = ∅, the joint LP infeasible) is reported
  as `Refuted` instead of being swallowed as a worst-case interval.
- `assumption_price_table` — all four side by side with width
  bought per assumption. Read it as a menu: each assumption is a
  purchase; this is the receipt.
- `ate_sensitivity_bounded` / `breakdown_bias` — ATE interval as a
  function of allowed selection bias, intersected with the outcome
  support so no row can report an impossible ATE (on a binary
  outcome every row stays inside `[-1, 1]`), and the bias magnitude
  at which the sign conclusion dies. "No selection on unobservables"
  becomes the end of a dial, not a default. `ate_sensitivity` remains
  the raw bias-model band — its signature carries no support, so it
  cannot be clamped: use it when the outcome range is unknown, not
  when it is known.
- `imbens_manski_ci` — sampling uncertainty layered on top of
  identification uncertainty (Imbens–Manski), covering the
  identified set rather than pretending it is a point.

The return type is the thesis: `Estimate::Point / Bounded /
Unidentified`. Code that wants a number must say what it does with
the other two cases. Intersecting bounds from incompatible
assumptions returns `None` — joint refutation is information.

One convention worth knowing: the ATE estimators classify against
`2·(y_hi − y_lo)`, the width of the trivial ATE range
`[y_lo − y_hi, y_hi − y_lo]`, so an identified ATE bound is always
`Point` or `Bounded`. `Unidentified` is the arm of the single-mean
estimators; from an ATE estimator it means "refuted, worst case
reported instead". `ate_mtr_mts_checked` tells the two apart.

## Validation

Textbook identities are asserted exactly (worst-case width =
support width; MTR+MTS = `[0, naive]` in the example), and a
constructed population with known ATE = 10 and selection bias 60
checks that every valid bound contains the truth while the naive
difference (70) does not estimate it.

Named repro tests (`tests/ob06_findings.rs`) pin the outside-review
findings: a support-clamped sensitivity sweep (no row can leave the
binary range `[-1, 1]`), monotonic widening in the bias allowance,
joint MTR+MTS refutation reported as refutation, and the
2×-support-width classification convention for the ATE estimators.

## Honest limitations

- Closed-form bounds for bounded outcomes and the MTR/MTS
  assumption family. No instrumental-variable (Balke–Pearl) sharp
  bounds, no covariate conditioning, no bounds under missingness
  mechanisms beyond worst case — those need an LP solver and are
  future work, stated rather than faked.
- Inputs are population quantities (means, shares). Sampling error
  enters only through `imbens_manski_ci` with caller-supplied
  standard errors; estimating bound standard errors from microdata
  is the caller's (or a future module's) job.
- Bounds are only as meaningful as the outcome support: an
  unbounded outcome gives unbounded worst-case bounds, correctly.

## Not this? Look next

- Need a point estimate under identifying assumptions (regression, IV)? This crate returns the interval the data identify and prices assumptions by width; it will not collapse bounds to a point for convenience.
- Need sequential/anytime inference? [anytime-valid](https://github.com/SuperInstance/anytime-valid). Inputs here are population quantities; sampling error only via `imbens_manski_ci` with caller-supplied SEs.
- No Balke–Pearl IV sharp bounds, no covariate conditioning — LP-solver territory, stated not faked. Unbounded outcome ⇒ unbounded worst-case bounds, correctly.

## Goes with

Recipe: missing-data/ATE problem → `ate_worst_case` bounds → `assumption_price_table` shows width bought by MTR/MTS → decide if an assumption is worth it → report bounds, not a point. Pair with [discrete-bayes-rs](https://github.com/SuperInstance/discrete-bayes-rs) only if priors over the unidentified region are explicitly wanted, labelled as such.

## Help improve / expand

- Balke–Pearl IV bounds via a small exact LP: state sharpness claim and test against known examples.
- Bound SE estimation from microdata: document estimator; CI coverage simulation required.
- Inputs where bounds exclude a feasible DGP's true value falsify sharpness — submit them.

## Where this fits

The identification member of the certificate-and-honesty family:
`mixing-certificates` refuses to certify chains that don't mix,
`proof-carrying-generation` refuses traces that break their spec,
`escrow-crdt`/`linear-budget` conserve budgets, and this crate
refuses to point-identify what the data leave set-identified. Same
move, different domain: say exactly what is known, price the rest.

Zero dependencies. MIT. `cargo run --example training_programme`
prints the full price table.
