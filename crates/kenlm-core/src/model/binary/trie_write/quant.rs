use super::plan::TrieWritePlan;
use crate::model::binary::shared::QUANT_TRIE_VERSION;
use crate::model::error::{KenlmError, Result};

impl QuantWriteTable {
    fn from_values(values: impl IntoIterator<Item = f32>, bits: u8) -> Self {
        let values = values
            .into_iter()
            .filter(|value| value.is_finite())
            .collect::<Vec<_>>();
        let bins = 1usize << bits;
        if values.is_empty() {
            return Self {
                values: vec![0.0; bins],
            };
        }
        let min = values.iter().copied().fold(f32::INFINITY, f32::min);
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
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

#[derive(Clone, Debug)]
pub(super) struct QuantWritePlan {
    pub(super) prob_bits: u8,
    pub(super) backoff_bits: u8,
    pub(super) middle_probs: Vec<QuantWriteTable>,
    pub(super) middle_backoffs: Vec<QuantWriteTable>,
    pub(super) longest_probs: QuantWriteTable,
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

pub(super) fn build_quant_write_plan(
    plan: &TrieWritePlan<'_>,
    order: usize,
    prob_bits: u8,
    backoff_bits: u8,
) -> QuantWritePlan {
    let middle_probs = (2..order)
        .map(|level| {
            QuantWriteTable::from_values(plan.levels[level].iter().map(|node| node.prob), prob_bits)
        })
        .collect();
    let middle_backoffs = (2..order)
        .map(|level| {
            QuantWriteTable::from_values(
                plan.levels[level].iter().map(|node| node.backoff),
                backoff_bits,
            )
        })
        .collect();
    let longest_probs =
        QuantWriteTable::from_values(plan.levels[order].iter().map(|node| node.prob), prob_bits);
    QuantWritePlan {
        prob_bits,
        backoff_bits,
        middle_probs,
        middle_backoffs,
        longest_probs,
    }
}

pub(super) fn write_quant_trie_tables(table: &mut [u8], quant: &QuantWritePlan) -> Result<()> {
    if table.len() < 8 {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    table[0] = QUANT_TRIE_VERSION;
    table[1] = quant.prob_bits;
    table[2] = quant.backoff_bits;
    let mut cursor = 8usize;
    for (prob_table, backoff_table) in quant.middle_probs.iter().zip(&quant.middle_backoffs) {
        write_quant_table(table, &mut cursor, prob_table)?;
        write_quant_table(table, &mut cursor, backoff_table)?;
    }
    write_quant_table(table, &mut cursor, &quant.longest_probs)?;
    Ok(())
}

fn write_quant_table(table: &mut [u8], cursor: &mut usize, quant: &QuantWriteTable) -> Result<()> {
    for value in &quant.values {
        let end = *cursor + size_of::<f32>();
        table
            .get_mut(*cursor..end)
            .ok_or(KenlmError::InvalidBinaryHeader)?
            .copy_from_slice(&value.to_le_bytes());
        *cursor = end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::QuantWriteTable;

    #[test]
    fn encoding_finds_the_first_of_the_closest_values() {
        for (min, max, bits) in [(-7.5, 0.0, 8), (-1.0, -0.999_999, 6), (-3.0, 5.0, 1)] {
            let table = QuantWriteTable::from_values([min, max], bits);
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
        let table = QuantWriteTable::from_values([-1.0, -1.0], 4);
        assert_eq!([-2.0, -1.0, 0.0].map(|value| table.encode(value)), [0; 3]);
        assert_eq!(table.encode(f32::NEG_INFINITY), 0);
    }
}
