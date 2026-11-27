use assize::{LadderPolicy, VerificationTier};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tiers = vec![
        VerificationTier::new("det_check", 0.80, 0.22, 0.02)?,
        VerificationTier::new("llm_judge", 4.00, 0.07, 0.015)?,
        VerificationTier::new("human_review", 12.50, 0.005, 0.005)?,
    ];
    let policy = LadderPolicy::new(tiers, 65.0, 320.0, 0.0, 0.11, 0.02, 0.35)?;

    let frontier = policy.thresholds();
    println!("Chow unverified cutoff: {:.4}", frontier.chow_threshold);
    for seg in &frontier.intervals {
        println!(
            "  p in [{:.3}, {:.3}] => {:<10} tier={:?}",
            seg.p_low, seg.p_high, seg.regime, seg.tier_id
        );
    }

    for &(p, seed) in &[(0.12, 1_u64), (0.45, 2), (0.80, 3), (0.96, 4), (0.996, 5)] {
        let dec = policy.decide(p, seed)?;
        println!(
            "p={:.3} -> regime={:<10} tier={:<14} audit_p={:.3} EV={:+.2}",
            p,
            dec.regime,
            dec.tier_id.as_deref().unwrap_or("-"),
            dec.audit_probability,
            dec.expected_value
        );
    }
    Ok(())
}
