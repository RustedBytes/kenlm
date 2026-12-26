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
    split_at_bytes(text, is_token_separator)
}

/// Characters that separate fields of an ARPA line.
pub(crate) const ARPA_SEPARATORS: [char; 4] = [' ', '\t', '\r', '\n'];

pub(crate) fn split_arpa_fields(line: &str) -> impl Iterator<Item = &str> {
    split_at_bytes(line, |byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
}

/// Returns the non-empty parts between separators, which must be ASCII.
///
/// Looking at bytes instead of characters makes loading and scoring faster.
fn split_at_bytes(text: &str, is_separator: impl Fn(u8) -> bool) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        let start = rest.bytes().position(|byte| !is_separator(byte))?;
        let part = &rest[start..];
        let end = part.bytes().position(&is_separator).unwrap_or(part.len());
        let (part, tail) = part.split_at(end);
        rest = tail;
        Some(part)
    })
}

#[cfg(test)]
mod tests {
    use super::{split_arpa_fields, split_tokens};

    #[test]
    fn only_ascii_whitespace_separates_tokens() {
        let tokens = split_tokens(" a\u{a0}b\tc\u{2003}d\x0be\0f \r\n").collect::<Vec<_>>();
        assert_eq!(tokens, ["a\u{a0}b", "c\u{2003}d", "e", "f"]);
        assert_eq!(split_tokens(" \t").count(), 0);
    }

    #[test]
    fn arpa_fields_keep_everything_but_separators() {
        let fields = split_arpa_fields("\t-1  a\u{a0}b\t\u{457}\x0b \r\n").collect::<Vec<_>>();
        assert_eq!(fields, ["-1", "a\u{a0}b", "\u{457}\x0b"]);
        assert_eq!(split_arpa_fields(" \t\r").count(), 0);
    }
}
