//! Token boundaries shared by every reader of corpora, queries and ARPA files.
//!
//! Like C++ KenLM, only ASCII bytes separate tokens. Unicode spaces such as
//! U+00A0 belong to the token, otherwise models trained elsewhere on such text
//! could not be read or would be scored differently.

/// Whether `byte` separates tokens in a corpus or a query.
///
/// NUL counts as a separator because the binary formats store NUL-terminated
/// words.
#[must_use]
pub const fn is_token_separator(byte: u8) -> bool {
    // Bitwise `|` keeps this branch-free for vectorization.
    (byte == b' ') | (byte == 0) | matches!(byte, b'\t'..=b'\r')
}

/// Splits a sentence into tokens.
pub fn split_tokens(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| c.is_ascii() && is_token_separator(c as u8))
        .filter(|token| !token.is_empty())
}

/// Characters that separate fields of an ARPA line.
pub(crate) const ARPA_SEPARATORS: [char; 4] = [' ', '\t', '\r', '\n'];

pub(crate) fn split_arpa_fields(line: &str) -> impl Iterator<Item = &str> {
    line.split(ARPA_SEPARATORS)
        .filter(|field| !field.is_empty())
}

#[cfg(test)]
mod tests {
    use super::split_tokens;

    #[test]
    fn only_ascii_whitespace_separates_tokens() {
        let tokens = split_tokens(" a\u{a0}b\tc\u{2003}d\x0be\0f \r\n").collect::<Vec<_>>();
        assert_eq!(tokens, ["a\u{a0}b", "c\u{2003}d", "e", "f"]);
        assert_eq!(split_tokens(" \t").count(), 0);
    }
}
