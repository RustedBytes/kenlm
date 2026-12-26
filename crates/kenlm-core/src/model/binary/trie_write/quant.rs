use crate::model::error::{KenlmError, Result};

impl QuantWriteTable {
    pub(super) fn from_values(values: impl Iterator<Item = f32>, bits: u8) -> Self {
        let (min, max) = values
            .filter(|value| value.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), value| {
                (min.min(value), max.max(value))
            });
        let bins = 1usize << bits;
        if min > max {
            return Self {
                values: vec![0.0; bins],
            };
        }
        if (max - min).abs() <= f32::EPSILON {
            return Self {
                values: vec![min; bins],
            };
        }
        let values = (0..bins)
            .map(|idx| {
                let ratio = idx as f32 / (bins - 1) as f32;
                min + (max - min) * ratio
            })
            .collect();
        Self { values }
    }

    /// The index of the closest value, the first one if several are.
    pub(super) fn encode(&self, value: f32) -> u64 {
        if !value.is_finite() {
            return 0;
        }
        // The values are sorted, so only the neighbors can be closest.
        let above = self.values.partition_point(|candidate| *candidate < value);
        let distance = |candidate: f32| (candidate - value).abs();
        let below = self.values[..above].last().map(|last| distance(*last));
        match (below, self.values.get(above)) {
            (Some(below), Some(next)) if distance(*next) < below => above as u64,
            (None, _) => above as u64,
            (Some(below), _) => self.values[..above]
                .partition_point(|candidate| distance(*candidate) > below)
                as u64,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct QuantWriteTable {
    pub(super) values: Vec<f32>,
}

pub(super) fn validate_quant_bits(bits: u8) -> Result<()> {
    if (1..=16).contains(&bits) {
        Ok(())
    } else {
        Err(KenlmError::UnsupportedBinaryLayout(format!(
            "quantized TRIE writer requires 1..=16 bits per table, got {bits}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::QuantWriteTable;

    #[test]
    fn encoding_finds_the_first_of_the_closest_values() {
        for (min, max, bits) in [(-7.5, 0.0, 8), (-1.0, -0.999_999, 6), (-3.0, 5.0, 1)] {
            let table = QuantWriteTable::from_values([min, max].into_iter(), bits);
            for step in -50..1050_i16 {
                let value = min + (max - min) * f32::from(step) / 1000.0;
                let mut best = 0;
                for (index, candidate) in table.values.iter().enumerate() {
                    if (candidate - value).abs() < (table.values[best] - value).abs() {
                        best = index;
                    }
                }
                assert_eq!(table.encode(value), best as u64, "{value} of {min}..{max}");
            }
        }
        let table = QuantWriteTable::from_values([-1.0, -1.0].into_iter(), 4);
        assert_eq!([-2.0, -1.0, 0.0].map(|value| table.encode(value)), [0; 3]);
        assert_eq!(table.encode(f32::NEG_INFINITY), 0);
    }
}
