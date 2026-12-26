use kenlm_core::is_token_separator;

use crate::estimate::config::{CountOptions, SpecialSymbolHandling};
use crate::estimate::error::CountError;

pub(crate) const BOS: &str = "<s>";

pub(crate) const EOS: &str = "</s>";

pub(crate) const UNK: &str = "<unk>";

pub(crate) const ASCII_TOKEN_SCAN_LANES: usize = 32;

pub(crate) fn is_special_symbol(token: &str) -> bool {
    matches!(token, BOS | EOS | UNK)
}

#[cfg(test)]
pub(crate) fn sentence_tokens(
    line: &str,
    options: CountOptions,
    line_number: usize,
) -> Result<Vec<String>, CountError> {
    let mut tokens = Vec::new();
    for_each_sentence_token(line, options, line_number, |token| {
        tokens.push(token.to_owned());
    })?;
    Ok(tokens)
}

pub(crate) fn for_each_sentence_token<'a>(
    line: &'a str,
    options: CountOptions,
    line_number: usize,
    mut callback: impl FnMut(&'a str),
) -> Result<(), CountError> {
    callback(BOS);
    for_each_token(line, options, line_number, &mut callback)?;
    callback(EOS);
    Ok(())
}

fn for_each_token<'a>(
    line: &'a str,
    options: CountOptions,
    line_number: usize,
    callback: &mut impl FnMut(&'a str),
) -> Result<(), CountError> {
    // Separators are ASCII, so token bounds are always character boundaries.
    let bytes = line.as_bytes();
    let mut token_start = None;
    let mut offset = 0usize;
    while let Some(chunk) = bytes[offset..].first_chunk::<ASCII_TOKEN_SCAN_LANES>() {
        if !contains_separator(chunk) {
            token_start.get_or_insert(offset);
            offset += ASCII_TOKEN_SCAN_LANES;
            continue;
        }

        for (lane, &byte) in chunk.iter().enumerate() {
            let idx = offset + lane;
            if is_token_separator(byte) {
                if let Some(start) = token_start.take() {
                    handle_corpus_token(&line[start..idx], options, line_number, callback)?;
                }
            } else {
                token_start.get_or_insert(idx);
            }
        }
        offset += ASCII_TOKEN_SCAN_LANES;
    }

    for idx in offset..bytes.len() {
        if is_token_separator(bytes[idx]) {
            if let Some(start) = token_start.take() {
                handle_corpus_token(&line[start..idx], options, line_number, callback)?;
            }
        } else {
            token_start.get_or_insert(idx);
        }
    }
    if let Some(start) = token_start {
        handle_corpus_token(&line[start..], options, line_number, callback)?;
    }

    Ok(())
}

/// Scans a whole fixed-size chunk without early exit so the compiler can
/// auto-vectorize the loop on stable Rust.
fn contains_separator(chunk: &[u8; ASCII_TOKEN_SCAN_LANES]) -> bool {
    chunk
        .iter()
        .fold(false, |found, &byte| found | is_token_separator(byte))
}

fn handle_corpus_token<'a>(
    token: &'a str,
    options: CountOptions,
    line_number: usize,
    callback: &mut impl FnMut(&'a str),
) -> Result<(), CountError> {
    if is_special_symbol(token) {
        match options.special_symbols {
            SpecialSymbolHandling::Reject => {
                return Err(CountError::SpecialSymbol {
                    line: line_number,
                    symbol: token.to_owned(),
                });
            }
            SpecialSymbolHandling::Skip => return Ok(()),
            SpecialSymbolHandling::Allow => {}
        }
    }
    callback(token);
    Ok(())
}
