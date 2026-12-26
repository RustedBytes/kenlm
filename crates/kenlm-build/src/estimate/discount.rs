use crate::estimate::error::BuildError;

/// What Kneser-Ney smoothing subtracts from counts.
///
/// The defaults are 0.75, 1 and 1.25.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscountConfig {
    /// Discount for a count of 1.
    pub d1: f64,
    /// Discount for a count of 2.
    pub d2: f64,
    /// Discount for counts of 3 and more.
    pub d3_plus: f64,
}

impl Default for DiscountConfig {
    fn default() -> Self {
        Self {
            d1: 0.75,
            d2: 1.0,
            d3_plus: 1.25,
        }
    }
}

impl DiscountConfig {
    pub(crate) fn validate(self) -> Result<(), BuildError> {
        for discount in [self.d1, self.d2, self.d3_plus] {
            if !discount.is_finite() || discount < 0.0 {
                return Err(BuildError::InvalidDiscount { discount });
            }
        }
        Ok(())
    }

    pub(crate) fn for_count(self, count: u64) -> f64 {
        match count {
            0 => 0.0,
            1 => self.d1,
            2 => self.d2,
            _ => self.d3_plus,
        }
    }
}

/// Number of n-grams with an adjusted count of 1, 2, 3 and 4.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CountsOfCounts([u64; 4]);

impl CountsOfCounts {
    pub(crate) fn add(&mut self, count: u64) {
        if let 1..=4 = count {
            self.0[count as usize - 1] += 1;
        }
    }
}

/// Closed-form discounts from equation 26 of Chen and Goodman.
pub(crate) fn chen_goodman_discount(
    counts: CountsOfCounts,
    order: usize,
) -> Result<DiscountConfig, BuildError> {
    let [n1, n2, n3, n4] = counts.0.map(|count| count as f64);
    if n1 == 0.0 || n2 == 0.0 || n3 == 0.0 {
        return Err(BuildError::DiscountEstimationUnavailable { order });
    }
    let y = n1 / (n1 + 2.0 * n2);
    let discount = DiscountConfig {
        d1: 1.0 - 2.0 * y * n2 / n1,
        d2: 2.0 - 3.0 * y * n3 / n2,
        d3_plus: 3.0 - 4.0 * y * n4 / n3,
    };
    if !(0.0..=1.0).contains(&discount.d1)
        || !(0.0..=2.0).contains(&discount.d2)
        || !(0.0..=3.0).contains(&discount.d3_plus)
    {
        return Err(BuildError::DiscountEstimationUnavailable { order });
    }
    Ok(discount)
}
