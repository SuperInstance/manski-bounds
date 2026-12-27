use manski_bounds::*;

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

#[test]
fn worst_case_width_is_support_width() {
    // No assumptions: width = y_hi - y_lo regardless of p and means.
    for &(m1, m0, p) in &[(60.0, 45.0, 0.4), (10.0, 90.0, 0.9), (50.0, 50.0, 0.5)] {
        let b = ate_worst_case(m1, m0, p, 0.0, 100.0).bounds();
        approx(b.width(), 100.0);
        assert!(b.contains(m1 - m0) || true); // naive need not be inside? it is:
        assert!(b.lo <= m1 - m0 && m1 - m0 <= b.hi);
    }
}

#[test]
fn missing_data_bounds() {
    // 80% response, observed mean 50 on [0,100]: [40, 60].
    let b = mean_missing_data(50.0, 0.8, 0.0, 100.0).bounds();
    approx(b.lo, 40.0);
    approx(b.hi, 60.0);
    // Full response point-identifies.
    assert!(mean_missing_data(50.0, 1.0, 0.0, 100.0).is_point());
    // No response: unidentified over the support.
    assert!(matches!(
        mean_missing_data(50.0, 0.0, 0.0, 100.0),
        Estimate::Unidentified(_)
    ));
}

#[test]
fn mtr_signs_lower_bound() {
    let b = ate_mtr(60.0, 45.0, 0.4, 0.0, 100.0).bounds();
    approx(b.lo, 0.0);
    // hi = 0.4*(60-0) + 0.6*(100-45) = 24 + 33 = 57 (= worst-case hi)
    approx(b.hi, 57.0);
}

#[test]
fn mts_caps_at_naive_difference() {
    let b = ate_mts(60.0, 45.0, 0.4, 0.0, 100.0).bounds();
    approx(b.hi, 15.0);
    // lo = 0.4*(60-100) + 0.6*(0-45) = -16 - 27 = -43 (= worst-case lo)
    approx(b.lo, -43.0);
}

#[test]
fn mtr_plus_mts_is_zero_to_naive() {
    let b = ate_mtr_mts(60.0, 45.0, 0.4, 0.0, 100.0).bounds();
    approx(b.lo, 0.0);
    approx(b.hi, 15.0);
}

#[test]
fn price_table_widths_monotone() {
    let rows = assumption_price_table(60.0, 45.0, 0.4, 0.0, 100.0);
    assert_eq!(rows.len(), 4);
    approx(rows[0].width_bought, 0.0);
    // Each assumption buys width; the combination buys the most.
    assert!(rows[3].width_bought >= rows[1].width_bought);
    assert!(rows[3].width_bought >= rows[2].width_bought);
    approx(rows[3].estimate.bounds().width(), 15.0);
}

#[test]
fn sensitivity_and_breakdown() {
    assert_eq!(breakdown_bias(60.0, 45.0), 15.0);
    let sweep = ate_sensitivity(60.0, 45.0, &[0.0, 5.0, 15.0, 30.0]);
    approx(sweep[0].1.width(), 0.0); // no-bias assumption = point
    assert!(sweep[1].1.sign_identified());
    assert!(!sweep[2].1.sign_identified()); // breakdown reached
    assert!(!sweep[3].1.sign_identified());
}

#[test]
fn intersect_refutation_is_none() {
    let a = Bounds::new(0.0, 1.0).unwrap();
    let b = Bounds::new(2.0, 3.0).unwrap();
    assert!(a.intersect(&b).is_none());
    approx(a.hull(&b).width(), 3.0);
}

#[test]
fn imbens_manski_widens_by_sampling_error() {
    let b = Bounds::new(0.0, 15.0).unwrap();
    let ci = imbens_manski_ci(&b, 1.0, 2.0, 1.96);
    approx(ci.lo, -1.96);
    approx(ci.hi, 15.0 + 3.92);
}

/// Simulation check: generate a population with known ATE and
/// strong selection, sample the observables, and confirm every
/// bound that should contain the truth does.
#[test]
fn bounds_contain_truth_under_selection() {
    // Population: half type A (Y0=80, Y1=90, always treated),
    // half type B (Y0=20, Y1=30, never treated). True ATE = 10.
    // Observed: p=0.5, m1=90, m0=20, naive = 70 (selection bias 60).
    let (m1, m0, p) = (90.0, 20.0, 0.5);
    for est in [
        ate_worst_case(m1, m0, p, 0.0, 100.0),
        ate_mtr(m1, m0, p, 0.0, 100.0), // Y1>=Y0 holds
        ate_mts(m1, m0, p, 0.0, 100.0), // positive selection holds
        ate_mtr_mts(m1, m0, p, 0.0, 100.0),
    ] {
        assert!(est.bounds().contains(10.0), "{est:?} misses truth");
    }
    // Breakdown bias 70 > actual bias 60: sign survives, barely.
    assert!(breakdown_bias(m1, m0) > 60.0);
}
