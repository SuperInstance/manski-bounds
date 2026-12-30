//! Partial identification: honest bounds when the data do not
//! point-identify the answer.
//!
//! Most causal software returns a point estimate plus a standard
//! error. The standard error measures sampling noise around an
//! answer the *assumptions* chose. When the assumptions are doing
//! the real work — missing outcomes, self-selected treatment — the
//! honest object is an interval: the set of values consistent with
//! the data and with explicitly stated assumptions. That is Manski's
//! partial identification programme (Manski 1990, 2003; Tamer 2010).
//!
//! This crate computes, in closed form:
//!
//! * **worst-case (no-assumption) bounds** on a mean with missing
//!   data and on the average treatment effect (ATE) with bounded
//!   outcomes;
//! * **monotone treatment response (MTR)** tightening
//!   (treatment never hurts anyone: `Y1 ≥ Y0`);
//! * **monotone treatment selection (MTS)** tightening
//!   (the treated are positively selected);
//! * intersections of assumption sets, each tightening priced in
//!   width so the reader sees what each assumption bought;
//! * **sensitivity sweeps**: how the ATE interval moves as an
//!   explicit selection-bias parameter grows, and the *breakdown
//!   point* at which the sign conclusion dies;
//! * an Imbens–Manski style confidence interval that adds sampling
//!   uncertainty on top of identification uncertainty instead of
//!   confusing the two.
//!
//! The return type is the thesis: [`Estimate`] is `Point`,
//! `Bounded`, or `Unidentified`, and code that wants a number must
//! say what it does with the other two cases.
//!
//! # Example
//!
//! ```
//! use manski_bounds::{ate_worst_case, Estimate};
//!
//! // Training programme, earnings outcome in [0, 100] (thousands).
//! // 40% treated; mean earnings 60 treated, 45 untreated.
//! let est = ate_worst_case(60.0, 45.0, 0.4, 0.0, 100.0);
//! match est {
//!     Estimate::Bounded(b) => {
//!         // The naive difference is +15. The data alone say:
//!         assert!((b.lo - (-43.0)).abs() < 1e-9);
//!         assert!((b.hi - 57.0).abs() < 1e-9);
//!         assert!(b.contains(0.0)); // sign not identified
//!     }
//!     _ => panic!("expected bounded"),
//! }
//! ```
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

use std::fmt;

/// An identification interval `[lo, hi]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    pub lo: f64,
    pub hi: f64,
}

impl Bounds {
    pub fn new(lo: f64, hi: f64) -> Option<Bounds> {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            Some(Bounds { lo, hi })
        } else {
            None
        }
    }
    pub fn width(&self) -> f64 {
        self.hi - self.lo
    }
    pub fn contains(&self, x: f64) -> bool {
        self.lo <= x && x <= self.hi
    }
    /// Sign is identified (interval excludes zero).
    pub fn sign_identified(&self) -> bool {
        self.lo > 0.0 || self.hi < 0.0
    }
    /// Intersection of two assumption sets' bounds. `None` means the
    /// assumptions are jointly refuted by the data — information,
    /// not an error to paper over.
    pub fn intersect(&self, other: &Bounds) -> Option<Bounds> {
        Bounds::new(self.lo.max(other.lo), self.hi.min(other.hi))
    }
    /// Hull (union bound): what survives if either assumption set
    /// might be the right one.
    pub fn hull(&self, other: &Bounds) -> Bounds {
        Bounds {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }
    /// Widen symmetrically by `delta` (sensitivity allowance).
    pub fn widen(&self, delta: f64) -> Bounds {
        Bounds {
            lo: self.lo - delta.abs(),
            hi: self.hi + delta.abs(),
        }
    }
}

impl fmt::Display for Bounds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{:.4}, {:.4}] (width {:.4})",
            self.lo,
            self.hi,
            self.width()
        )
    }
}

/// What the data + assumptions actually deliver. Handling all three
/// arms is the discipline this crate exists to enforce.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Estimate {
    /// Point-identified (width zero, or an assumption that delivers
    /// a point).
    Point(f64),
    /// Set-identified: every value in the interval is consistent
    /// with data + assumptions; nothing outside is.
    Bounded(Bounds),
    /// The assumptions say nothing beyond the outcome support.
    Unidentified(Bounds),
}

impl Estimate {
    pub fn bounds(&self) -> Bounds {
        match self {
            Estimate::Point(x) => Bounds { lo: *x, hi: *x },
            Estimate::Bounded(b) | Estimate::Unidentified(b) => *b,
        }
    }
    pub fn is_point(&self) -> bool {
        matches!(self, Estimate::Point(_))
    }
}

/// Classify an interval against the width of the trivial range the
/// estimator can reach.
///
/// The ATE estimators classify against `2·(y_hi − y_lo)` — the width
/// of the trivial ATE range `[y_lo − y_hi, y_hi − y_lo]` — so an
/// identified ATE bound is always `Point` or `Bounded`, never
/// `Unidentified`: the no-assumption worst-case ATE has width
/// exactly one support width, half the trivial range. This 2×
/// support-width convention is a documented contract, not an
/// oversight. `Unidentified` is therefore the arm of the
/// single-mean estimators (missing data); an ATE estimator's
/// `Unidentified` arm means "the assumption set was refuted, the
/// worst-case bounds are reported instead" (see
/// [`ate_mtr_mts_checked`]).
fn classify(b: Bounds, support_width: f64) -> Estimate {
    if b.width() <= 1e-12 {
        Estimate::Point(b.lo)
    } else if b.width() >= support_width - 1e-12 {
        Estimate::Unidentified(b)
    } else {
        Estimate::Bounded(b)
    }
}

/// Worst-case bounds on a population mean when a fraction of
/// outcomes is missing and the outcome lies in `[y_lo, y_hi]`.
///
/// `observed_mean` is the mean among the observed, `p_observed` the
/// observed fraction. The missing could all be at either extreme:
///
/// ```text
/// E[Y] ∈ [ p·m + (1−p)·y_lo ,  p·m + (1−p)·y_hi ]
/// ```
///
/// Width is `(1−p)·(y_hi−y_lo)`: missingness priced exactly.
pub fn mean_missing_data(observed_mean: f64, p_observed: f64, y_lo: f64, y_hi: f64) -> Estimate {
    assert!((0.0..=1.0).contains(&p_observed), "p_observed in [0,1]");
    assert!(y_lo <= y_hi, "empty support");
    let p = p_observed;
    let b = Bounds {
        lo: p * observed_mean + (1.0 - p) * y_lo,
        hi: p * observed_mean + (1.0 - p) * y_hi,
    };
    classify(b, y_hi - y_lo)
}

/// Manski worst-case bounds on the ATE `E[Y1 − Y0]`, outcome in
/// `[y_lo, y_hi]`, treated fraction `p`, observed conditional means
/// `mean_treated = E[Y|D=1]`, `mean_untreated = E[Y|D=0]`.
///
/// Each potential-outcome mean is bounded by its missing-data bound
/// (the counterfactual arm is entirely missing), and the ATE bound
/// is the difference of the extremes. Width is exactly the support
/// width `y_hi − y_lo` — with no assumptions the data locate the
/// ATE only within one full support, whatever the sample size.
/// That sentence is the reason this crate exists.
pub fn ate_worst_case(
    mean_treated: f64,
    mean_untreated: f64,
    p_treated: f64,
    y_lo: f64,
    y_hi: f64,
) -> Estimate {
    assert!((0.0..=1.0).contains(&p_treated), "p_treated in [0,1]");
    assert!(y_lo <= y_hi, "empty support");
    let p = p_treated;
    // E[Y1]: observed for treated, missing for untreated.
    let y1 = Bounds {
        lo: p * mean_treated + (1.0 - p) * y_lo,
        hi: p * mean_treated + (1.0 - p) * y_hi,
    };
    // E[Y0]: observed for untreated, missing for treated.
    let y0 = Bounds {
        lo: (1.0 - p) * mean_untreated + p * y_lo,
        hi: (1.0 - p) * mean_untreated + p * y_hi,
    };
    let ate = Bounds {
        lo: y1.lo - y0.hi,
        hi: y1.hi - y0.lo,
    };
    classify(ate, 2.0 * (y_hi - y_lo))
}

/// ATE bounds under **monotone treatment response**: `Y1 ≥ Y0` for
/// everyone (treatment never hurts). MTR signs the lower bound at
/// zero and tightens the upper bound:
///
/// ```text
/// ATE ∈ [ 0 ,  p·(m1−y_lo) + (1−p)·(y_hi−m0) ]  ∩  worst-case
/// ```
/// (Manski 1997). The assumption is strong and sometimes credible
/// (a training programme you can ignore; a drug with no side
/// effects — usually not). The width reduction is the price tag.
pub fn ate_mtr(
    mean_treated: f64,
    mean_untreated: f64,
    p_treated: f64,
    y_lo: f64,
    y_hi: f64,
) -> Estimate {
    let wc = ate_worst_case(mean_treated, mean_untreated, p_treated, y_lo, y_hi).bounds();
    let p = p_treated;
    let mtr = Bounds {
        lo: 0.0,
        hi: p * (mean_treated - y_lo) + (1.0 - p) * (y_hi - mean_untreated),
    };
    match wc.intersect(&mtr) {
        Some(b) => classify(b, 2.0 * (y_hi - y_lo)),
        // Data refute MTR jointly with the support: report the
        // worst-case bounds. Callers that need the refutation itself
        // intersect the assumption intervals themselves
        // (`Bounds::intersect`) or use `ate_mtr_mts_checked`.
        None => Estimate::Unidentified(wc),
    }
}

/// ATE bounds under **monotone treatment selection**: the treated
/// would do at least as well as the untreated in either arm
/// (`E[Yd|D=1] ≥ E[Yd|D=0]`, positive selection). MTS caps the ATE
/// at the naive difference and floors it symmetrically:
///
/// ```text
/// ATE ∈ [ p·(m1−y_hi) + (1−p)·(y_lo−m0) ,  m1 − m0 ]  ∩  worst-case
/// ```
/// (Manski & Pepper 2000). Positive selection is the usual story
/// for voluntary programmes; under it the naive difference is an
/// *upper* bound, not an estimate.
pub fn ate_mts(
    mean_treated: f64,
    mean_untreated: f64,
    p_treated: f64,
    y_lo: f64,
    y_hi: f64,
) -> Estimate {
    let wc = ate_worst_case(mean_treated, mean_untreated, p_treated, y_lo, y_hi).bounds();
    let p = p_treated;
    let mts = Bounds {
        lo: p * (mean_treated - y_hi) + (1.0 - p) * (y_lo - mean_untreated),
        hi: mean_treated - mean_untreated,
    };
    match wc.intersect(&mts) {
        Some(b) => classify(b, 2.0 * (y_hi - y_lo)),
        None => Estimate::Unidentified(wc),
    }
}

/// ATE bounds under MTR + MTS jointly (the classic Manski–Pepper
/// combination): `[0, m1 − m0]` intersected with worst case. Often
/// the first assumption set that signs the effect — and the width
/// table shows exactly which assumption did the signing.
///
/// When the data refute MTR and MTS *jointly* (the two identified
/// sets do not overlap) this function cannot say so: it collapses
/// the refutation into `Estimate::Unidentified(worst case)`, which
/// reads like "nothing is known" rather than "these two assumptions
/// cannot both hold". Use [`ate_mtr_mts_checked`] for the
/// refutation as a first-class result.
pub fn ate_mtr_mts(
    mean_treated: f64,
    mean_untreated: f64,
    p_treated: f64,
    y_lo: f64,
    y_hi: f64,
) -> Estimate {
    let a = ate_mtr(mean_treated, mean_untreated, p_treated, y_lo, y_hi).bounds();
    let b = ate_mts(mean_treated, mean_untreated, p_treated, y_lo, y_hi).bounds();
    match a.intersect(&b) {
        Some(x) => classify(x, 2.0 * (y_hi - y_lo)),
        None => Estimate::Unidentified(
            ate_worst_case(mean_treated, mean_untreated, p_treated, y_lo, y_hi).bounds(),
        ),
    }
}

/// The outcome of a joint assumption check: either the assumptions
/// agree with the data and deliver bounds, or the data refute them
/// jointly — an empty intersection, which is information rather than
/// an error to paper over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AssumptionCheck {
    /// The assumptions are jointly consistent with the data.
    Identified(Estimate),
    /// The assumptions are jointly refuted: the identified sets under
    /// MTR and under MTS do not overlap (the joint LP is infeasible).
    Refuted {
        /// Bounds under monotone treatment response alone.
        mtr: Bounds,
        /// Bounds under monotone treatment selection alone.
        mts: Bounds,
    },
}

impl AssumptionCheck {
    /// True when the data refute the assumption set jointly.
    pub fn is_refuted(&self) -> bool {
        matches!(self, AssumptionCheck::Refuted { .. })
    }
    /// The identified bounds, or `None` when the assumptions are
    /// jointly refuted.
    pub fn bounds(&self) -> Option<Bounds> {
        match self {
            AssumptionCheck::Identified(e) => Some(e.bounds()),
            AssumptionCheck::Refuted { .. } => None,
        }
    }
}

/// ATE bounds under MTR + MTS with joint refutation reported as
/// refutation instead of a fallback interval.
///
/// Each assumption is intersected with the worst-case bounds; if the
/// two identified sets do not overlap, the data refute MTR and MTS
/// *jointly* — the closed-form joint LP is infeasible — and the
/// result is [`AssumptionCheck::Refuted`], carrying each assumption's
/// own interval so the conflict is visible.
///
/// The legacy [`ate_mtr_mts`] cannot say this: it reports the
/// worst-case bounds instead, which reads like "nothing is known"
/// where the truth is "these two assumptions cannot both hold".
pub fn ate_mtr_mts_checked(
    mean_treated: f64,
    mean_untreated: f64,
    p_treated: f64,
    y_lo: f64,
    y_hi: f64,
) -> AssumptionCheck {
    let wc = ate_worst_case(mean_treated, mean_untreated, p_treated, y_lo, y_hi).bounds();
    let p = p_treated;
    let mtr = Bounds {
        lo: 0.0,
        hi: p * (mean_treated - y_lo) + (1.0 - p) * (y_hi - mean_untreated),
    };
    let mts = Bounds {
        lo: p * (mean_treated - y_hi) + (1.0 - p) * (y_lo - mean_untreated),
        hi: mean_treated - mean_untreated,
    };
    let mtr_set = mtr.intersect(&wc);
    let mts_set = mts.intersect(&wc);
    let joint = match (mtr_set, mts_set) {
        (Some(a), Some(b)) => a.intersect(&b),
        _ => None,
    };
    match joint {
        Some(x) => AssumptionCheck::Identified(classify(x, 2.0 * (y_hi - y_lo))),
        None => AssumptionCheck::Refuted {
            mtr: mtr_set.unwrap_or(mtr),
            mts: mts_set.unwrap_or(mts),
        },
    }
}

/// One row of an assumption price table: what an assumption set
/// delivers and how much width it removed versus worst case.
#[derive(Debug, Clone)]
pub struct AssumptionRow {
    pub name: &'static str,
    pub estimate: Estimate,
    /// Width removed relative to worst-case bounds (≥ 0).
    pub width_bought: f64,
}

/// The price table: worst case, MTR, MTS, MTR+MTS side by side.
/// Read it as: each assumption is a purchase; here is what it buys.
pub fn assumption_price_table(
    mean_treated: f64,
    mean_untreated: f64,
    p_treated: f64,
    y_lo: f64,
    y_hi: f64,
) -> Vec<AssumptionRow> {
    let wc = ate_worst_case(mean_treated, mean_untreated, p_treated, y_lo, y_hi);
    let wc_w = wc.bounds().width();
    let rows = [
        ("worst-case (no assumptions)", wc),
        (
            "MTR (treatment never hurts)",
            ate_mtr(mean_treated, mean_untreated, p_treated, y_lo, y_hi),
        ),
        (
            "MTS (positive selection)",
            ate_mts(mean_treated, mean_untreated, p_treated, y_lo, y_hi),
        ),
        (
            "MTR + MTS",
            ate_mtr_mts(mean_treated, mean_untreated, p_treated, y_lo, y_hi),
        ),
    ];
    rows.into_iter()
        .map(|(name, estimate)| AssumptionRow {
            name,
            width_bought: (wc_w - estimate.bounds().width()).max(0.0),
            estimate,
        })
        .collect()
}

/// Sensitivity of the ATE to selection bias. Model: the naive
/// difference `m1 − m0` equals ATE + bias, with `|bias| ≤ delta`.
/// Returns ATE bounds as a function of the allowed bias, for a
/// sweep of deltas. At `delta = 0` this is the point-identifying
/// assumption "no selection on unobservables", shown as the end of
/// a dial rather than a default.
///
/// This is the bias model alone: the band is **not** intersected with
/// the outcome support, because this signature carries no support.
/// On a binary outcome it can therefore leave the ATE's logical range
/// (a naive difference of `+0.2576` at `delta = 0.75` gives
/// `+1.0076`). Use [`ate_sensitivity_bounded`] for a sweep whose
/// rows respect the outcome support.
pub fn ate_sensitivity(
    mean_treated: f64,
    mean_untreated: f64,
    deltas: &[f64],
) -> Vec<(f64, Bounds)> {
    let naive = mean_treated - mean_untreated;
    deltas
        .iter()
        .map(|&d| {
            (
                d,
                Bounds {
                    lo: naive - d.abs(),
                    hi: naive + d.abs(),
                },
            )
        })
        .collect()
}

/// Sensitivity sweep intersected with the outcome support: every row
/// is the bias-model band `naive ± delta` intersected with the
/// assumption-free ATE bounds (`ate_worst_case`).
///
/// The intersection is what makes the rows honest. The worst-case
/// ATE interval has width exactly `y_hi − y_lo` and lies inside the
/// trivial ATE range `[y_lo − y_hi, y_hi − y_lo]`, so each row of
/// this sweep is a set of values the data *and* the support actually
/// allow: on a binary outcome every row stays inside `[-1, 1]`.
/// Rows widen monotonically with `delta` and never escape the
/// support.
pub fn ate_sensitivity_bounded(
    mean_treated: f64,
    mean_untreated: f64,
    p_treated: f64,
    y_lo: f64,
    y_hi: f64,
    deltas: &[f64],
) -> Vec<(f64, Bounds)> {
    let naive = mean_treated - mean_untreated;
    let wc = ate_worst_case(mean_treated, mean_untreated, p_treated, y_lo, y_hi).bounds();
    deltas
        .iter()
        .map(|&d| {
            let raw = Bounds {
                lo: naive - d.abs(),
                hi: naive + d.abs(),
            };
            // The naive difference lies in the worst-case interval, so
            // the intersection is non-empty for consistent inputs; the
            // fallback keeps the row valid for inconsistent ones.
            (d, raw.intersect(&wc).unwrap_or(wc))
        })
        .collect()
}

/// Breakdown bias: the smallest selection bias `delta` at which the
/// sign conclusion from the naive difference is lost. If the naive
/// difference is 15, selection bias of 15 explains it away entirely;
/// whether 15 is a lot is a substantive judgement the number forces
/// into the open.
pub fn breakdown_bias(mean_treated: f64, mean_untreated: f64) -> f64 {
    (mean_treated - mean_untreated).abs()
}

/// Imbens–Manski style confidence interval: identification interval
/// widened by sampling uncertainty of the two bound estimates.
/// `se_lo`, `se_hi` are standard errors of the bound estimators,
/// `z` the normal critical value (1.96 for 95%). This is the
/// standard large-sample construction (Imbens & Manski 2004) in its
/// simple form: cover the *identified set*, not a point. It does
/// not fix identification failure — it prices sampling noise
/// honestly on top of it.
pub fn imbens_manski_ci(bounds: &Bounds, se_lo: f64, se_hi: f64, z: f64) -> Bounds {
    Bounds {
        lo: bounds.lo - z * se_lo.abs(),
        hi: bounds.hi + z * se_hi.abs(),
    }
}

/// Bounds on a probability (binary outcome, support `[0, 1]`)
/// with missing data — the special case behind "what fraction
/// really…" questions with non-response.
pub fn probability_missing_data(observed_rate: f64, p_observed: f64) -> Estimate {
    mean_missing_data(observed_rate, p_observed, 0.0, 1.0)
}
