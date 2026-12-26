/// The 64-bit MurmurHash that KenLM uses for words.
pub fn murmur_hash64a(data: &[u8], seed: u64) -> u64 {
    const M: u64 = 0xc6a4a7935bd1e995;
    const R: u32 = 47;
    let len = data.len() as u64;
    let mut h = seed ^ len.wrapping_mul(M);

    let (chunks, tail) = data.as_chunks::<8>();
    for chunk in chunks {
        let mut k = u64::from_le_bytes(*chunk);
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h ^= k;
        h = h.wrapping_mul(M);
    }

    for (idx, byte) in tail.iter().enumerate() {
        h ^= u64::from(*byte) << (idx * 8);
    }
    if !tail.is_empty() {
        h = h.wrapping_mul(M);
    }

    h ^= h >> R;
    h = h.wrapping_mul(M);
    h ^= h >> R;
    h
}

/// Reads up to 64 bits that start at any bit position.
///
/// # Panics
///
/// Panics if the bits are not inside `data` or `bit_width` exceeds 64.
pub fn bitpack_get(data: &[u8], bit_offset: usize, bit_width: usize) -> u64 {
    assert!(bit_width <= 64);
    if bit_width == 0 {
        return 0;
    }
    let tail = &data[bit_offset / 8..];
    let shift = bit_offset % 8;
    assert!((shift + bit_width).div_ceil(8) <= tail.len());
    // At most 9 bytes are involved.
    let window = match tail.first_chunk::<16>() {
        Some(bytes) => u128::from_le_bytes(*bytes),
        None => {
            let mut bytes = [0_u8; 16];
            bytes[..tail.len()].copy_from_slice(tail);
            u128::from_le_bytes(bytes)
        }
    };
    ((window >> shift) as u64) & (u64::MAX >> (64 - bit_width))
}

/// Writes the lowest `bit_width` bits of `value` at any bit position.
///
/// # Panics
///
/// Panics if the bits are not inside `data` or `bit_width` exceeds 64.
pub fn bitpack_set(data: &mut [u8], bit_offset: usize, bit_width: usize, value: u64) {
    assert!(bit_width <= 64);
    for bit in 0..bit_width {
        let absolute = bit_offset + bit;
        let byte = absolute / 8;
        let mask = 1_u8 << (absolute % 8);
        if ((value >> bit) & 1) == 1 {
            data[byte] |= mask;
        } else {
            data[byte] &= !mask;
        }
    }
}
