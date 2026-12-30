//! Repro tests for the ob-06 findings against manski-bounds
//! (FINDINGS.md of the causal-uq-lab builder, 2026-12-29/30).
//!
//! F1 — `ate_sensitivity` returned the naive ± delta band without
//! intersecting the outcome support: on a binary outcome the sweep
//! printed `+1.0076` at `delta = 0.75`, impossible for an outcome
//! in {0, 1}.
//! F2 — `Estimate::Unidentified` is unreachable for the
//! single-assumption ATE estimators: they classify against 2× the
//! support width, the width of the trivial ATE range. By design; the
//! convention is pinned here as a contract.
//! F3 — `ate_mtr_mts` masked joint refutation as
//! `Unidentified(worst case)`.

use manski_bounds::*;

/// Binary-outcome fixture of the causal-uq-lab study (209 complete
/// cases): treated share, treated mean, untreated mean. The naive
/// difference is +0.2576.
const P_TREATED: f64 = 0.6842105263157895;
const M1: f64 = 0.7272727272727273;
const M0: f64 = 0.4696969696969697;

const DELTAS: [f64; 8] = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75];

/// F1: the support-respecting sweep never leaves the binary range, and
/// the row that used to print +1.0076 is now inside the support.
#[test]
fn f01_ate_sensitivity_bounded_stays_inside_the_outcome_support() {
    let naive = M1 - M0;
    // The finding's arithmetic: the raw bias-model band leaves [-1, 1].
    assert!(
        naive + 0.75 > 1.0,
        "fixture no longer reproduces the finding"
    );

    let rows = ate_sensitivity_bounded(M1, M0, P_TREATED, 0.0, 1.0, &DELTAS);
    assert_eq!(rows.len(), DELTAS.len());

    let wc = ate_worst_case(M1, M0, P_TREATED, 0.0, 1.0).bounds();
    for (delta, b) in &rows {
        assert!(
            b.lo >= -1.0 && b.hi <= 1.0,
            "delta {delta}: {b} escapes the binary ATE range"
        );
        assert!(
            b.lo >= wc.lo - 1e-12 && b.hi <= wc.hi + 1e-12,
            "delta {delta}: {b} escapes the worst-case bounds {wc}"
        );
        assert!(
            b.contains(naive),
            "delta {delta}: {b} drops the naive difference"
        );
    }

    // The row the builder printed as [-0.4924, +1.0076] is now the
    // worst-case interval: the bias allowance is wide enough to reach
    // the ends of what the data allow.
    let (delta, b) = rows.last().copied().unwrap();
    assert_eq!(delta, 0.75);
    assert_eq!(b.lo, wc.lo);
    assert_eq!(b.hi, wc.hi);
    assert!(b.hi <= 1.0 && b.lo >= -1.0);
}

/// F1: the bounded sweep widens with the bias allowance and never
/// escapes the support.
#[test]
fn f01_ate_sensitivity_bounded_is_monotone_in_delta() {
    let rows = ate_sensitivity_bounded(M1, M0, P_TREATED, 0.0, 1.0, &DELTAS);
    let widths: Vec<f64> = rows.iter().map(|(_, b)| b.width()).collect();
    for pair in widths.windows(2) {
        assert!(
            pair[1] >= pair[0] - 1e-12,
            "width shrank as delta grew: {widths:?}"
        );
    }
    // No bias allowed: the band collapses to the naive difference.
    assert!((rows[0].1.width()).abs() < 1e-12);
    assert!((rows[0].1.lo - (M1 - M0)).abs() < 1e-12);
    // Every row stays inside the trivial ATE range of a {0, 1} outcome.
    for (_, b) in &rows {
        assert!(b.lo >= -1.0 && b.hi <= 1.0, "{b} escapes the support");
    }
}

/// F2 (by design): the ATE estimators classify against 2× the support
/// width — the width of the trivial ATE range `[y_lo − y_hi,
/// y_hi − y_lo]` — so an identified ATE bound is never
/// `Unidentified`. `Unidentified` stays the arm of the single-mean
/// estimators. The threshold is a documented convention, not changed
/// here.
#[test]
fn f02_ate_estimators_never_report_unidentified_for_an_identified_set() {
    for &(m1, m0, p) in &[
        (60.0, 45.0, 0.4),
        (0.0, 100.0, 0.5),
        (100.0, 0.0, 0.5),
        (50.0, 70.0, 0.3),
    ] {
        assert!(
            !matches!(
                ate_worst_case(m1, m0, p, 0.0, 100.0),
                Estimate::Unidentified(_)
            ),
            "ATE worst case reported Unidentified for ({m1}, {m0}, {p})"
        );
    }
    // The single-mean estimator does use the arm.
    assert!(matches!(
        probability_missing_data(0.5, 0.0),
        Estimate::Unidentified(_)
    ));
    // The worst-case ATE interval sits inside the trivial ATE range.
    let wc = ate_worst_case(M1, M0, P_TREATED, 0.0, 1.0).bounds();
    assert!(wc.lo >= -1.0 && wc.hi <= 1.0);
    assert!((wc.width() - 1.0).abs() < 1e-12);
}

/// F3: treated mean 0 and untreated mean 1 on [0, 1] force ATE = 0
/// under MTR and ATE = −1 under MTS. The data refute the two
/// assumptions jointly, and the checked API says so.
#[test]
fn f03_ate_mtr_mts_checked_reports_joint_refutation() {
    let r = ate_mtr_mts_checked(0.0, 1.0, 0.5, 0.0, 1.0);
    assert!(r.is_refuted());
    assert!(r.bounds().is_none());
    match r {
        AssumptionCheck::Refuted { mtr, mts } => {
            // MTR alone forces ATE = 0; MTS alone forces ATE = -1.
            assert_eq!((mtr.lo, mtr.hi), (0.0, 0.0));
            assert_eq!((mts.lo, mts.hi), (-1.0, -1.0));
        }
        other => panic!("expected joint refutation, got {other:?}"),
    }
    // The legacy API cannot say this and falls back to the worst case.
    let legacy = ate_mtr_mts(0.0, 1.0, 0.5, 0.0, 1.0);
    assert!(matches!(legacy, Estimate::Unidentified(_)));
    assert_eq!(legacy.bounds(), Bounds { lo: -1.0, hi: 0.0 });
}

/// F3: consistent assumptions deliver bounds, not a refutation.
#[test]
fn f03_ate_mtr_mts_checked_reports_bounds_when_consistent() {
    let r = ate_mtr_mts_checked(60.0, 45.0, 0.4, 0.0, 100.0);
    assert!(!r.is_refuted());
    let b = r.bounds().expect("identified bounds");
    assert_eq!((b.lo, b.hi), (0.0, 15.0));
    assert!(matches!(
        r,
        AssumptionCheck::Identified(Estimate::Bounded(_))
    ));
}

/// F3: a joint set that pins the ATE to a point is point-identified,
/// not refuted.
#[test]
fn f03_ate_mtr_mts_checked_reports_a_point_when_the_joint_set_is_one() {
    let r = ate_mtr_mts_checked(0.0, 0.0, 0.5, 0.0, 1.0);
    assert!(!r.is_refuted());
    assert!(matches!(r, AssumptionCheck::Identified(Estimate::Point(_))));
    let b = r.bounds().expect("identified bounds");
    assert!((b.lo).abs() < 1e-12 && (b.hi).abs() < 1e-12);
}
