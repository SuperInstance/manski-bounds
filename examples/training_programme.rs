//! A voluntary training programme: what do the data actually say,
//! assumption by assumption?
use manski_bounds::{assumption_price_table, ate_sensitivity_bounded, breakdown_bias};

fn main() {
    // Earnings (thousands, support [0,100]); 40% enrol;
    // mean 60 enrolled, 45 not. Naive difference: +15.
    let (m1, m0, p) = (60.0, 45.0, 0.4);
    println!("naive difference: {:+.1}", m1 - m0);
    println!("\nassumption price table:");
    for row in assumption_price_table(m1, m0, p, 0.0, 100.0) {
        println!(
            "  {:<34} {}  (bought {:.1} width)",
            row.name,
            row.estimate.bounds(),
            row.width_bought
        );
    }
    println!(
        "\nbreakdown selection bias: {:.1} (bias this large explains the naive gap away)",
        breakdown_bias(m1, m0)
    );
    println!("\nsensitivity sweep (intersected with the outcome support):");
    for (delta, b) in ate_sensitivity_bounded(m1, m0, p, 0.0, 100.0, &[0.0, 5.0, 10.0, 15.0, 25.0])
    {
        println!(
            "  |bias| <= {delta:>5.1}  ATE in {b}  sign identified: {}",
            b.sign_identified()
        );
    }
}
